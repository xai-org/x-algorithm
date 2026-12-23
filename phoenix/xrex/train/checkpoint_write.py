# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import json
import logging
import os
import secrets
from collections import namedtuple
from typing import Callable

import jax
import numpy as np
from jax.experimental import multihost_utils
from opentelemetry.trace import Tracer

from xrex.models.model_utils import unwrap_tree
from xrex.utils import checkpoint_o2, checkpointing
from xrex.utils import metrics as metrics_utils
from xrex.utils.aot import JittedOrCompiled
from xrex.utils.tracer import MockTracer

rank_logger = logging.getLogger("rank")


def install_offload_state(trainer) -> None:
    state_sharding = trainer.state_sharding.purge_opt_state()
    host_sharding = trainer.host_sharding.purge_opt_state()

    def d2h_copy(src, dst):
        del dst
        return jax.device_put(src, host_sharding)

    trainer.offload_state = JittedOrCompiled(
        jax.jit(
            d2h_copy,
            in_shardings=(state_sharding, host_sharding),
            out_shardings=host_sharding,
            donate_argnums=1,
            keep_unused=True,
        )
    )


def register_offload_state(trainer) -> None:
    state_shape = trainer.state_shape.purge_opt_state()
    trainer.register_jit_function(trainer.offload_state, state_shape, state_shape, phase="early")


def barrier(self, name: str) -> None:
    multihost_utils.sync_global_devices(name)


def get_checkpoint_path(self, ctx) -> str:
    if (
        checkpoint_o2.is_nfs_free_o2(self.checkpoint_config.checkpoint_dir)
        and not self.checkpoint_config.encrypt
    ):
        return checkpoint_o2.local_scratch_checkpoint_path(
            self.checkpoint_config.checkpoint_dir,
            ctx.run.name,
            self.elapsed_samples,
            ctx.run.run_id,
            process_index=jax.process_index(),
        )
    return ctx.run.checkpoint_path(self.checkpoint_config.checkpoint_dir, self.elapsed_samples)


def _maybe_cleanup_local_o2_scratch(self, ctx, *, exclude_paths: tuple[str, ...] = ()) -> None:
    if getattr(self, "_o2_local_scratch_cleaned", False):
        return
    self._o2_local_scratch_cleaned = True
    ckpt_cfg = getattr(self, "checkpoint_config", None)
    if ckpt_cfg is None:
        return
    ckpt_dir = getattr(ckpt_cfg, "checkpoint_dir", None)
    if not checkpoint_o2.is_nfs_free_o2(ckpt_dir) or getattr(ckpt_cfg, "encrypt", False):
        return
    run = getattr(ctx, "run", None)
    run_name = getattr(run, "name", None) or getattr(self, "name", "")
    try:
        checkpoint_o2.cleanup_stale_local_scratch(
            ckpt_dir,
            run_name,
            process_index=jax.process_index(),
            exclude_paths=exclude_paths,
        )
    except Exception:
        rank_logger.warning("Startup sweep of local O2 scratch failed", exc_info=True)


def _o2_uploader(self) -> checkpoint_o2.Uploader:
    uploader = getattr(self, "_o2_checkpoint_uploader", None)
    if uploader is None:
        uploader = checkpoint_o2.uploader(
            self.checkpoint_config,
            process_index=jax.process_index(),
            process_count=jax.process_count(),
        )
        self._o2_checkpoint_uploader = uploader
    return uploader


def save_checkpoint(
    self,
    tag: str | None = None,
    blocking: bool = False,
    callback: Callable[[int, str], None] | None = None,
    tracer: Tracer | None = None,
    checkpoint_index: int | None = None,
    checksum_dict: dict | None = None,
):
    if not tracer:
        tracer = MockTracer()
    if not hasattr(jax._src.config, "enable_memories"):
        _FakeState = namedtuple("_FakeState", ["value"])
        jax._src.config.enable_memories = _FakeState(value=True)

    path = self.get_checkpoint_path(self.ctx)
    encrypt_checkpoint = self.checkpoint_config.encrypt
    nfs_free_o2 = (
        checkpoint_o2.is_nfs_free_o2(self.checkpoint_config.checkpoint_dir)
        and not encrypt_checkpoint
    )
    if nfs_free_o2:
        self._maybe_cleanup_local_o2_scratch(self.ctx, exclude_paths=(path,))
    o2_url = None
    if checkpoint_o2.o2_root(self.checkpoint_config.checkpoint_dir) is not None:
        o2_url = checkpoint_o2.checkpoint_url(self.checkpoint_config.checkpoint_dir, path)

    if getattr(self, "_restored_encrypted", False) and not encrypt_checkpoint:
        raise ValueError(
            "restored from an ENCRYPTED checkpoint but checkpoint_config.encrypt is "
            "false — refusing to downgrade to plaintext saves; set "
            "checkpoint_config.encrypt=true with encryption_key_id/encryption_context"
        )
    kms_client = None
    if encrypt_checkpoint:
        if self.checkpoint_config.encryption_key_id is None:
            raise ValueError(
                "checkpoint_config.encrypt requires checkpoint_config.encryption_key_id"
            )
        missing_context = {"domain", "run"} - self.checkpoint_config.encryption_context.keys()
        if missing_context:
            raise ValueError(
                "encrypted checkpoint context is missing " + ", ".join(sorted(missing_context))
            )
        import hashlib

        import xai_kms

        encryption_context = dict(self.checkpoint_config.encryption_context)
        nonce_dest = o2_url if o2_url is not None else path
        encryption_context["mint_nonce"] = hashlib.sha256(os.fsencode(nonce_dest)).hexdigest()
        kms_client = xai_kms.KmsClient.from_cluster_env(
            key_id=self.checkpoint_config.encryption_key_id,
            encryption_context=encryption_context,
        )

    with tracer.start_as_current_span("write_checksum"):
        if self.checkpoint_config.write_checksums:
            if checksum_dict is None:
                rank_logger.info("Computing checksums for state")
                checksum_dict = self.checksum_dict()
            if jax.process_index() == 0:
                os.makedirs(path, exist_ok=True)
                with open(f"{path}/checksums.{jax.process_index()}.json", "w") as f:
                    json.dump(checksum_dict, f)
                    rank_logger.info(
                        "Wrote %i checksums to %s",
                        len(checksum_dict["shard_checksums"]),
                        f.name,
                    )

    checkpointing.wait_until_finished()
    next_ckpt_index = (
        checkpoint_index if checkpoint_index is not None else self.current_ckpt_index + 1
    )

    def _callback(
        elapsed_samples: int = self.elapsed_samples,
        elapsed_tokens: int = self.elapsed_tokens,
        trainer_step: int = self.step,
    ) -> None:
        self.current_ckpt_index = next_ckpt_index
        metrics_utils.addto("checkpoints_done", ((elapsed_samples, self.current_ckpt_index),), ())

        if not nfs_free_o2:
            self.ctx.meta.record_completed_checkpoint(
                self.checkpoint_config.checkpoint_dir,
                elapsed_samples,
                self.current_ckpt_index,
                elapsed_tokens,
                trainer_step,
                self.checkpoint_config.checkpoint_ttl,
            )

        if callback is not None:
            callback(self.elapsed_samples, path)

    if self.checkpoint_config.save_method != "orbax":
        raise ValueError(
            f"save_method={self.checkpoint_config.save_method!r} is retired: the "
            '"tensorstore" save arm (xai_checkpointing background_save_ts plus its '
            "d2h offload staging) was removed because no fork configuration ever "
            "selected it — orbax is the only writer whose output the serving "
            "loader and repack tooling accept. Leave save_method unset (it "
            'defaults to "orbax"); the field survives only because stored '
            "run-configs serialize it and strict from_dict would reject a "
            "deleted key."
        )
    checkpointing.save_checkpoint(
        unwrap_tree(self.state),
        path=path,
        callback=_callback,
        tag=tag,
        blocking=blocking,
        timeout_secs=self.checkpoint_config.timeout_secs,
        chunked=self.checkpoint_config.checkpoint_chunked,
        compressed=self.checkpoint_config.checkpoint_compressed,
        chunk_byte_size=self.checkpoint_config.checkpoint_chunk_size_bytes,
        ocdbt_target_data_file_size=self.checkpoint_config.checkpoint_ocdbt_target_data_file_size,
        tracer=tracer,
        save_concurrent_gb=self.checkpoint_config.save_concurrent_gb,
        kms_client=kms_client,
        encryption_chunk_size=self.checkpoint_config.encryption_chunk_size_bytes,
        local_scratch_only=nfs_free_o2 and kms_client is None,
    )
    if o2_url is not None and (not blocking or nfs_free_o2):
        nonce = multihost_utils.broadcast_one_to_all(
            np.frombuffer(secrets.token_bytes(8), dtype=np.int32)
        )
        attempt = np.asarray(nonce, dtype=np.int32).tobytes().hex()
        finalize_on_o2 = nfs_free_o2 and kms_client is None
        on_before_commit = None
        if finalize_on_o2 and jax.process_index() == 0:
            saved_elapsed = self.elapsed_samples
            saved_tokens = self.elapsed_tokens
            saved_step = self.step
            saved_index = next_ckpt_index
            saved_ttl = self.checkpoint_config.checkpoint_ttl
            saved_run = self.ctx.run
            saved_cfg = self

            def on_before_commit() -> None:
                checkpoint_o2.write_checkpoint_records(
                    o2_url,
                    saved_run,
                    saved_cfg,
                    elapsed_samples=saved_elapsed,
                    checkpoint_index=saved_index,
                    checkpoint_ttl=saved_ttl,
                    elapsed_tokens=saved_tokens,
                    step=saved_step,
                    notify=False,
                )

        upload = _o2_uploader(self).submit(
            path,
            o2_url,
            tag or "orbax-ckpt",
            attempt,
            finalize_on_o2=finalize_on_o2,
            on_before_commit=on_before_commit,
        )
        if blocking and nfs_free_o2:
            ok = upload.wait(timeout=checkpoint_o2.UPLOAD_TIMEOUT_SECS)
            all_ok = multihost_utils.process_allgather(np.array([int(ok)], dtype=np.int32))
            if not np.all(all_ok):
                raise checkpoint_o2.CheckpointUploadError(
                    f"blocking NFS-free O2 upload failed on one or more ranks for {o2_url}"
                )


def install(trainer_cls) -> None:
    trainer_cls.barrier = barrier
    trainer_cls.get_checkpoint_path = get_checkpoint_path
    trainer_cls._maybe_cleanup_local_o2_scratch = _maybe_cleanup_local_o2_scratch
    trainer_cls.save_checkpoint = save_checkpoint
