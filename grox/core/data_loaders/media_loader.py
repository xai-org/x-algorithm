import asyncio
import logging
import os
import random
import traceback
from urllib.parse import urlparse

import httpx
from blobstore_http.cdn_downloader import CDNDownloader
from broadcast_tools.broadcast import BroadcastLoader
from grox.config.config import grox_config
from grox.core.clients.nightowl_client import NightOwlClient
from grox.core.data_loaders.data_types import (
    BroadcastMetadata,
    Image,
    Post,
    RankingQuery,
    Video,
)
from grox.core.data_loaders.descendant_hydrator import DescendantHydrator
from grox.core.data_loaders.descendant_id_provider import DescendantIdProvider
from grox.core.data_loaders.embedding_ranked_key_frames import EmbeddingRankedKeyFrames
from grox.core.lm.convo import Image as ConvoImage
from grox.core.lm.convo import Video as ConvoVideo
from grox_fetcher_client import GroxFetcherClient
from html_render.tweet_render_for_grox import TweetRenderForGrox
from monitor.metrics import Metrics
from strato_http.queries.media_entities import StratoMediaEntities
from strato_http.queries.video_subtitle import StratoVideoSubtitle
from tenacity import retry, stop_after_attempt, wait_fixed
from video_tools.image import (
    enhance_image_with_clahe,
    process_image_bytes,
    resize_tile,
    side_by_side,
)
from video_tools.key_frames import ShotKeyFramesExtractor
from video_tools.subtitles import SubtitleAligner
from video_tools.video_frames import VideoFramesExtractor

logger = logging.getLogger(__name__)

_VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm")
_VIDEO_DURATION_LIMIT_MINUTES = 360
_VIDEO_MAX_ESTIMATED_BYTES = int(2 * 1024**3)
_MAX_URL_VIDEOS_PER_POST = 7
_COMBINED_VIEW_MIN_IMAGES = 5
_COMBINED_VIEW_MAX_ASPECT = 3
_ARTICLE_MEDIA_COUNT_BUCKETS = (1.0, 2.0, 4.0, 8.0, 16.0, 25.0, 40.0, 60.0, 80.0, 100.0)


def _create_descendant_id_provider() -> DescendantIdProvider | None:
    nightowl_config = grox_config.nightowl
    if nightowl_config is not None:
        logger.info("Creating NightOwl descendant ID provider")
        client = NightOwlClient(
            endpoint=nightowl_config.endpoint,
            timeout=nightowl_config.timeout,
        )
        return DescendantIdProvider(client)

    logger.warning("NightOwl config not set; descendant ID provider unavailable")
    return None


class MediaLoader:
    strato_video_subtitle = StratoVideoSubtitle()
    strato_media_entities = StratoMediaEntities()
    descendant_id_provider = _create_descendant_id_provider()
    descendant_hydrator = DescendantHydrator()
    cdn_downloader = CDNDownloader()
    tweet_render = TweetRenderForGrox(pool_size=2, max_contexts_per_browser=5)
    grox_fetcher_client = GroxFetcherClient(use_sharding=False, timeout=120)
    _broadcast_loader: BroadcastLoader | None = None

    @classmethod
    def _metrics_attributes(cls) -> dict[str, str]:
        return {"pid": str(os.getpid())}

    @classmethod
    @retry(stop=stop_after_attempt(2), wait=wait_fixed(1), reraise=True)
    async def _download(cls, url: str) -> bytes | None:
        return await cls.cdn_downloader.getNonGraceful(url)

    @classmethod
    def _ton_vid_url(cls, url: str) -> str | None:
        parsed = urlparse(url)
        path_parts = parsed.path.strip("/").split("/")
        if len(path_parts) < 2:
            return None
        media_type, blob_id = path_parts[0], path_parts[1]
        if not str.isdigit(blob_id):
            return None
        remaining_path = [part for part in path_parts[2:] if part != "pu"]
        if not remaining_path:
            return None
        ext = remaining_path[-1].split(".")[-1]
        remaining_path[-1] = f"{blob_id}.{ext}"
        new_path = "/".join([media_type, blob_id] + remaining_path)
        return f"https://bs.atla.twitter.com/{new_path}"

    @classmethod
    def get_fav_count(cls, post: Post) -> int:
        if post and post.counts:
            like_count = post.counts.likes or 0
            return like_count
        else:
            return 0

    @classmethod
    def post_media_is_screenshot_target(cls, post: Post) -> bool:
        if not post:
            return False
        image_count = 0
        video_count = 0
        if post.media:
            for medium in post.media:
                if isinstance(medium, Image):
                    image_count += 1
                elif isinstance(medium, Video):
                    video_count += 1
        return image_count >= 2 and video_count == 0

    @classmethod
    async def hydrate_screenshot(cls, post: Post) -> None:
        if not post.screenshot or not post.screenshot.convo_image:
            Metrics.counter("media_loader.hydrate_screenshot.count").add(
                1, attributes=cls._metrics_attributes()
            )
            try:
                screenshot_bytes = await cls.tweet_render.take_screenshot(post.id)
                if screenshot_bytes:
                    resized = resize_tile(
                        screenshot_bytes,
                        grox_config.media_hydration.deluxe_image_tile_size,
                    )
                    post.screenshot = Image(
                        id=post.id, url=None, convo_image=ConvoImage(content=resized)
                    )
                else:
                    logger.error(f"screenshot bytes for post {post.id}, returned empty")
            except Exception:
                logger.error(
                    f"failed to hydrate screenshot for post {post.id}, error: {traceback.format_exc()}"
                )

    @classmethod
    async def hydrate_self_replies(cls, post: Post, num_results: int = 3) -> None:
        if (
            not grox_config.media_hydration.enable_self_replies
            or post.ancestors
            or post.self_replies is not None
            or not post.user
            or post.user.id is None
        ):
            return
        if cls.descendant_id_provider is None:
            logger.warning("No descendant id provider available")
            return
        try:
            self_reply_ids = await cls.descendant_id_provider.fetch_self_replies(
                int(post.id), post.user.id
            )
            oldest_ids = sorted(self_reply_ids)[:num_results]
            hydrated = await cls.descendant_hydrator.hydrate(oldest_ids)
            post.self_replies = sorted(
                hydrated, key=lambda p: int(p.id) if p.id.isdigit() else 0
            )
        except Exception:
            Metrics.counter("media_loader.hydrate_self_replies.error").add(
                1, attributes=cls._metrics_attributes()
            )
            logger.error(
                f"Failed to fetch/hydrate self replies for post {post.id}, error: {traceback.format_exc()}"
            )
            post.self_replies = []

    @classmethod
    async def hydrate_post(
        cls, post: Post, *, include_descendants: bool = True
    ) -> None:
        Metrics.counter("media_loader.hydrate_post.count").add(
            1, attributes=cls._metrics_attributes()
        )
        fav_count = cls.get_fav_count(post)
        is_high_fav = (
            fav_count >= grox_config.media_hydration.deluxe_fav_count_threshold
        )

        if include_descendants and is_high_fav and not post.ancestors:
            if cls.descendant_id_provider is None:
                logger.warning("No descendant id provider available")
            else:
                try:
                    descendant_ids = await cls.descendant_id_provider.fetch(
                        int(post.id)
                    )
                    hydrated = await cls.descendant_hydrator.hydrate(descendant_ids)
                    post.descendants = hydrated if len(hydrated) >= 3 else []
                except Exception:
                    Metrics.counter("media_loader.hydrate_post.error").add(
                        1, attributes=cls._metrics_attributes()
                    )
                    logger.error(
                        f"Failed to fetch/hydrate descendants, error: {traceback.format_exc()}"
                    )
                    post.descendants = []

        if fav_count >= grox_config.media_hydration.deluxe_min_fav_count_threshold:
            await cls.hydrate_self_replies(post)

        ranked_posts = cls.ranked_posts_associated(post)
        max_post_count = grox_config.media_hydration.max_post_count
        posts_to_hydrate = ranked_posts[:max_post_count]
        media_tasks = [
            cls.hydrate_media(
                post_to_hydrate, post.id == post_to_hydrate.id, is_high_fav
            )
            for post_to_hydrate in posts_to_hydrate
        ]
        await asyncio.gather(*media_tasks)

        if (
            grox_config.media_hydration.enable_screenshot
            and (
                cls.post_media_is_screenshot_target(post)
                or cls.post_media_is_screenshot_target(post.quoted_post)
            )
            and not post.ancestors
            and is_high_fav
        ):
            await cls.hydrate_screenshot(post)

        if grox_config.media_hydration.enable_combined_view:
            if cls.post_media_is_screenshot_target(post):
                await cls.hydrate_combined_view(post)
            if post.quoted_post and cls.post_media_is_screenshot_target(
                post.quoted_post
            ):
                await cls.hydrate_combined_view(post.quoted_post, source="quoted")

    @classmethod
    async def hydrate_combined_view(cls, post: Post, source: str = "post") -> None:
        outcome = "failed"
        try:
            if not await cls._sort_in_display_order(post):
                outcome = "unordered"
            else:
                images = [
                    m.convo_image.content
                    for m in post.media or []
                    if isinstance(m, Image) and m.convo_image
                ]
                view = None
                if len(images) >= _COMBINED_VIEW_MIN_IMAGES and len(images) == len(
                    post.media or []
                ):
                    view = side_by_side(images, _COMBINED_VIEW_MAX_ASPECT)
                if view:
                    tile_size = grox_config.media_hydration.deluxe_image_tile_size
                    post.combined_view = Image(
                        id=post.id,
                        url=None,
                        convo_image=ConvoImage(content=resize_tile(view, tile_size)),
                    )
                outcome = "built" if view else "none"
        except Exception:
            logger.error(
                f"failed to hydrate combined view for post {post.id}, error: {traceback.format_exc()}"
            )
        Metrics.counter("media_loader.hydrate_combined_view.count").add(
            1,
            attributes={
                **cls._metrics_attributes(),
                "outcome": outcome,
                "source": source,
            },
        )

    @classmethod
    async def _sort_in_display_order(cls, post: Post) -> bool:
        media = post.media or []
        if len(media) < 2:
            return True
        entities = await cls.strato_media_entities.fetch(int(post.id))
        position = {
            str(e.get("mediaKey", {}).get("mediaId")): i for i, e in enumerate(entities)
        }
        if any((m.id or "") not in position for m in media):
            logger.warning(
                f"Post {post.id}: display order doesn't place every medium, keeping the loaded order"
            )
            return False
        post.media = sorted(media, key=lambda m: position[m.id or ""])
        return True

    @classmethod
    def ranked_posts_associated(cls, post: Post) -> list[Post]:
        posts = sorted(
            post.ancestors or [],
            key=lambda p: p.counts.likes if p.counts and p.counts.likes else 0,
        )
        posts.append(post)
        result = posts[::-1]
        if post.self_replies:
            result.extend(post.self_replies)
        return result

    @classmethod
    async def _hydrate_url_video(
        cls, video: Video, is_main_post: bool, is_high_fav: bool
    ) -> None:
        try:
            await cls.hydrate_video(video, is_main_post, is_high_fav)
        except Exception:
            Metrics.counter("media_loader.hydrate_url_video_failed.count").add(
                1, attributes=cls._metrics_attributes()
            )
            logger.warning(
                f"failed to hydrate URL video id={video.id} url={video.url} "
                f"is_main_post={is_main_post} is_high_fav={is_high_fav}, error: {traceback.format_exc()}"
            )

    @classmethod
    def _extract_video_urls(cls, post: Post) -> list[str]:
        if not post.urls:
            return []
        existing_video_urls: set[str] = set()
        if post.media:
            for medium in post.media:
                if isinstance(medium, Video) and medium.url:
                    existing_video_urls.add(medium.url)
        video_urls = []
        for url in post.urls:
            parsed = urlparse(url)
            if (
                parsed.path.lower().endswith(_VIDEO_EXTENSIONS)
                and url not in existing_video_urls
            ):
                video_urls.append(url)
                if len(video_urls) >= _MAX_URL_VIDEOS_PER_POST:
                    break
        return video_urls

    @classmethod
    def _sample_article_media(
        cls, post_id: str, media: list[Image | Video]
    ) -> list[Image | Video]:
        total = len(media)
        attrs = cls._metrics_attributes()
        Metrics.histogram(
            "media_loader.article_media.count",
            explicit_bucket_boundaries_advisory=_ARTICLE_MEDIA_COUNT_BUCKETS,
        ).record(total, attributes=attrs)

        limit = grox_config.media_hydration.max_article_media
        if limit is None or total <= limit:
            return media

        sampled = (
            []
            if limit <= 0
            else [media[i] for i in sorted(random.sample(range(total), limit))]
        )
        dropped = total - len(sampled)
        Metrics.counter("media_loader.article_media_sampled.count").add(
            1, attributes=attrs
        )
        Metrics.counter("media_loader.article_media_dropped.count").add(
            dropped, attributes=attrs
        )
        logger.info(
            f"Post {post_id}: randomly sampled {len(sampled)}/{total} article media items"
        )
        return sampled

    @classmethod
    async def hydrate_media(
        cls, post: Post, is_main_post: bool = False, is_high_fav: bool = False
    ) -> None:
        logger.info(f"hydrating medium {post.id}", extra=cls._metrics_attributes())
        tasks = []
        if post.media:
            should_enable_clahe_enhancement = (
                grox_config.media_hydration.enable_clahe_enhancement
                and is_main_post
                and is_high_fav
            )
            should_enable_light_dark_enhancement = (
                grox_config.media_hydration.enable_light_dark_enhancement
                and is_main_post
            )
            for medium in post.media:
                if isinstance(medium, Image):
                    tasks.append(
                        cls.hydrate_image(
                            medium,
                            should_enable_light_dark_enhancement,
                            is_high_fav and is_main_post,
                            should_enable_clahe_enhancement,
                        )
                    )
                elif isinstance(medium, Video):
                    tasks.append(
                        cls.hydrate_video(
                            medium,
                            is_main_post,
                            is_high_fav,
                            should_enable_clahe_enhancement,
                        )
                    )
        if post.broadcast_metadata and post.broadcast_metadata.thumbnail_image:
            tasks.append(cls.hydrate_image(post.broadcast_metadata.thumbnail_image))
            tasks.append(cls.hydrate_broadcast(post.broadcast_metadata))
        if post.cardsV2:
            for cardV2 in post.cardsV2:
                if cardV2.legacy_card:
                    if cardV2.legacy_card.thumbnail_image:
                        tasks.append(
                            cls.hydrate_image(
                                cardV2.legacy_card.thumbnail_image, False, False
                            )
                        )
                    if cardV2.legacy_card.poll_cards:
                        for poll_card in cardV2.legacy_card.poll_cards:
                            if poll_card.choice_image:
                                tasks.append(
                                    cls.hydrate_image(
                                        poll_card.choice_image, False, False
                                    )
                                )
                elif cardV2.unified_cards:
                    for unified_card in cardV2.unified_cards:
                        if unified_card.media:
                            if isinstance(unified_card.media, Image):
                                tasks.append(
                                    cls.hydrate_image(unified_card.media, False, False)
                                )
                            elif isinstance(unified_card.media, Video):
                                tasks.append(
                                    cls.hydrate_video(
                                        unified_card.media, is_main_post, is_high_fav
                                    )
                                )
        if post.article_metadata and is_high_fav:
            if post.article_metadata.media:
                post.article_metadata.media = cls._sample_article_media(
                    post.id, post.article_metadata.media
                )
                for medium in post.article_metadata.media:
                    if isinstance(medium, Image):
                        tasks.append(cls.hydrate_image(medium, False, False))
                    elif isinstance(medium, Video):
                        tasks.append(cls.hydrate_video(medium, is_main_post, False))
            if post.article_metadata.cover_media:
                tasks.append(
                    cls.hydrate_image(post.article_metadata.cover_media, False, False)
                )
        if post.list_metadata and is_high_fav:
            if post.list_metadata.banner_image:
                tasks.append(
                    cls.hydrate_image(post.list_metadata.banner_image, False, False)
                )
        if post.chat_group_metadata and is_high_fav:
            if post.chat_group_metadata.group_avatar:
                tasks.append(
                    cls.hydrate_image(
                        post.chat_group_metadata.group_avatar, False, False
                    )
                )
        if (
            grox_config.media_hydration.enable_url_videos
            and is_main_post
            and is_high_fav
        ):
            video_urls = cls._extract_video_urls(post)
            if video_urls:
                post.url_videos = [Video(url=url) for url in video_urls]
                for video in post.url_videos:
                    tasks.append(
                        cls._hydrate_url_video(video, is_main_post, is_high_fav)
                    )
        await asyncio.gather(*tasks)
        if post.quoted_post:
            await cls.hydrate_media(post.quoted_post, is_main_post, is_high_fav)

    @classmethod
    async def hydrate_image(
        cls,
        image: Image,
        enable_light_dark_enhancement: bool = False,
        is_deluxe: bool = False,
        enable_clahe_enhancement: bool = False,
    ) -> None:
        if not image.url:
            return
        Metrics.counter("media_loader.hydrate_image.count").add(
            1, attributes=cls._metrics_attributes()
        )
        url = image.url
        try:
            bs = await cls._download(url)
        except Exception:
            logger.error(
                f"failed to download image {url}, error: {traceback.format_exc()}"
            )
            Metrics.counter("media_loader.hydrate_image_failed.count").add(
                1, attributes=cls._metrics_attributes()
            )
            raise
        if not bs:
            return
        image_tile_size = (
            grox_config.media_hydration.deluxe_image_tile_size
            if is_deluxe
            else grox_config.media_hydration.image_tile_size
        )
        logger.info(f"image config image_tile_size {image_tile_size}")

        if enable_clahe_enhancement:
            try:
                image.clahe_image = ConvoImage(
                    content=enhance_image_with_clahe(bs, image_tile_size)
                )
            except Exception:
                logger.info(
                    f"failed to apply CLAHE enhancement for image {image.url}, error: {traceback.format_exc()}"
                )
                Metrics.counter(
                    "media_loader.clahe_enhancement_image_failed.count"
                ).add(1, attributes=cls._metrics_attributes())

        if enable_light_dark_enhancement:
            processed = process_image_bytes(bs, image_tile_size)
            image.convo_image = ConvoImage(content=processed.convo_image)
            if processed.dark_mode_image:
                image.dark_mode_image = ConvoImage(content=processed.dark_mode_image)
            if processed.light_mode_image:
                image.light_mode_image = ConvoImage(content=processed.light_mode_image)
        else:
            image.convo_image = ConvoImage(content=resize_tile(bs, image_tile_size))

    @classmethod
    async def _download_video(
        cls, url: str, fallback_on_cdn_error: bool = False
    ) -> tuple[bytes | None, str]:
        ton_url = cls._ton_vid_url(url)
        try:
            video_bytes = await cls._download(url)
        except httpx.HTTPStatusError as e:
            if not fallback_on_cdn_error or e.response.status_code < 500 or not ton_url:
                raise
            logger.warning(
                f"video returned HTTP {e.response.status_code}, falling back to internal blobstore: {ton_url}"
            )
            Metrics.counter("media_loader.hydrate_video_ton_fallback.count").add(
                1,
                attributes={
                    **cls._metrics_attributes(),
                    "status": str(e.response.status_code),
                },
            )
            video_bytes = None
        except httpx.TransportError as e:
            if (
                not fallback_on_cdn_error
                or isinstance(e, httpx.PoolTimeout)
                or not ton_url
            ):
                raise
            err_type = type(e).__name__
            logger.warning(
                f"video CDN request failed with {err_type}, falling back to internal blobstore: {ton_url}"
            )
            Metrics.counter("media_loader.hydrate_video_ton_fallback.count").add(
                1, attributes={**cls._metrics_attributes(), "status": err_type}
            )
            video_bytes = None
        if not video_bytes and ton_url:
            return await cls._download(ton_url), ton_url
        return video_bytes, url

    @classmethod
    async def hydrate_video(
        cls,
        video: Video,
        is_main_post: bool = False,
        is_high_fav: bool = False,
        enable_clahe_enhancement: bool = False,
    ) -> None:
        candidate_urls: list[str] = []
        high_bitrate = False
        if video.videoInfo and video.videoInfo.durationMillis:
            duration_ms = video.videoInfo.durationMillis
            if duration_ms < 1000 * 60 * 30:
                Metrics.counter("media_loader.hydrate_video_under_30m.count").add(
                    1, attributes=cls._metrics_attributes()
                )
            if duration_ms >= 1000 * 60 * 30:
                Metrics.counter("media_loader.hydrate_video_over_30m.count").add(
                    1, attributes=cls._metrics_attributes()
                )
            if duration_ms >= 1000 * 60 * 60 * 5:
                Metrics.counter("media_loader.hydrate_video_over_5hr.count").add(
                    1, attributes=cls._metrics_attributes()
                )

            duration_limit_ms = _VIDEO_DURATION_LIMIT_MINUTES * 60 * 1000
            if duration_ms <= duration_limit_ms:
                if (
                    is_main_post and is_high_fav
                ) or grox_config.media_hydration.highest_video_bitrate:
                    variants = video.videoInfo.get_highest_variants_within(
                        duration_ms, _VIDEO_MAX_ESTIMATED_BYTES
                    )
                    candidate_urls = [v.url for v in variants if v.url]
                    high_bitrate = True
                else:
                    best_variant = video.videoInfo.get_best_variant()
                    if best_variant and best_variant.url:
                        candidate_urls = [best_variant.url]
            else:
                logger.info(
                    f"Skipping video download since duration is {duration_ms} and limit is {duration_limit_ms}"
                )

        elif video.animatedGifInfo:
            Metrics.counter("media_loader.hydrate_gif.count").add(
                1, attributes=cls._metrics_attributes()
            )
            logger.info("Downloading a gif")
            best_variant = (
                video.animatedGifInfo.get_highest_variant()
                if is_main_post and is_high_fav
                else video.animatedGifInfo.get_best_variant()
            )
            if best_variant and best_variant.url:
                candidate_urls = [best_variant.url]
        elif video.url:
            candidate_urls = [video.url]
        if not candidate_urls:
            return
        url = candidate_urls[0]
        Metrics.counter("media_loader.hydrate_video.count").add(
            1, attributes=cls._metrics_attributes()
        )
        try:
            video_bytes, url = await cls._download_video(
                candidate_urls[0], fallback_on_cdn_error=high_bitrate
            )
            if not video_bytes:
                Metrics.counter("media_loader.hydrate_video_failed.count").add(
                    1, attributes=cls._metrics_attributes()
                )
                return
            subtitles = None
            if grox_config.media_hydration.enable_video_subtitles and video.id:
                try:
                    subtitles = await cls.fetch_video_subtitles(video.id)
                except Exception:
                    logger.warning(
                        f"failed to fetch subtitles for video {video.id}, error: {traceback.format_exc()}"
                    )
                    Metrics.counter(
                        "media_loader.fetch_video_subtitles_failed.count"
                    ).add(1, attributes=cls._metrics_attributes())

            video.convo_video = await cls.construct_convo_video(
                video_bytes,
                subtitles,
                is_main_post,
                is_high_fav,
                enable_clahe_enhancement,
                video.motion_reveal,
                enable_general_overlay=video.general_overlay,
                max_duration=video.crop_seconds,
                key_frames_ranking=video.key_frames_ranking,
            )
            Metrics.counter("media_loader.hydrate_video_success.count").add(
                1, attributes=cls._metrics_attributes()
            )
        except Exception:
            logger.error(
                f"failed to download video {url}, error: {traceback.format_exc()}"
            )
            Metrics.counter("media_loader.hydrate_video_failed.count").add(
                1, attributes=cls._metrics_attributes()
            )
            raise
        if (
            grox_config.media_hydration.enable_video_preview_image
            and is_main_post
            and is_high_fav
        ):
            await cls.hydrate_video_preview(video, is_deluxe=True)

    @classmethod
    async def hydrate_video_preview(cls, video: Video, is_deluxe: bool) -> None:
        if video.convo_video is None or not video.url or not video.videoInfo:
            return
        tile_size = (
            grox_config.media_hydration.deluxe_image_tile_size
            if is_deluxe
            else grox_config.media_hydration.image_tile_size
        )
        try:
            bs = await cls._download(video.url)
            if not bs:
                return
            preview = resize_tile(bs, tile_size)
        except Exception:
            logger.warning(
                f"failed to hydrate video preview {video.url}, error: {traceback.format_exc()}"
            )
            Metrics.counter("media_loader.hydrate_video_preview_failed.count").add(
                1, attributes=cls._metrics_attributes()
            )
            return
        video.convo_video.preview_image = preview
        Metrics.counter("media_loader.hydrate_video_preview.count").add(
            1, attributes=cls._metrics_attributes()
        )

    @classmethod
    def _get_broadcast_loader(cls) -> BroadcastLoader:
        if cls._broadcast_loader is None:
            cls._broadcast_loader = BroadcastLoader(
                bearer_token=os.environ.get("X_API_BEARER", ""),
                guest_token=os.environ.get("BROADCAST_GUEST_TOKEN"),
            )
        return cls._broadcast_loader

    @classmethod
    async def _extract_broadcast_video(
        cls, broadcast_metadata: BroadcastMetadata
    ) -> Video:
        config = grox_config.media_hydration
        result = await cls._get_broadcast_loader().load_broadcast(
            broadcast_metadata.broadcast_id,
            media_key=broadcast_metadata.media_key,
            max_frames=config.video_max_frames,
            tile_size=config.video_tile_size,
            max_duration=broadcast_metadata.crop_seconds,
        )
        frames = result.video.frames
        if not frames:
            raise ValueError(
                f"No frames for broadcast {broadcast_metadata.broadcast_id}"
            )
        interval = (
            (frames[-1].time_sec - frames[0].time_sec) / (len(frames) - 1)
            if len(frames) > 1
            else 1.0
        )
        return Video(
            convo_video=ConvoVideo(
                frames=[frame.frame for frame in frames],
                duration=interval,
                total_duration=result.video.sampled_duration,
            )
        )

    @classmethod
    async def hydrate_broadcast(cls, broadcast_metadata: BroadcastMetadata) -> None:
        Metrics.counter("media_loader.hydrate_broadcast.count").add(
            1, attributes=cls._metrics_attributes()
        )
        try:
            if grox_config.media_hydration.enable_local_broadcast_frame_extraction:
                broadcast_metadata.video = await cls._extract_broadcast_video(
                    broadcast_metadata
                )
            else:
                logger.info("Hydrating broadcast frames from grox-fetcher")
                broadcast_data = await cls.grox_fetcher_client.fetch_broadcast(
                    broadcast_metadata.broadcast_id,
                    broadcast_metadata.media_key,
                    dedup_video_frames=False,
                )
                if not broadcast_data or not broadcast_data.broadcast_content:
                    Metrics.counter("media_loader.hydrate_broadcast_failed.count").add(
                        1, attributes=cls._metrics_attributes()
                    )
                    return
                broadcast_content = broadcast_data.broadcast_content
                frames = [frame.frame for frame in broadcast_content.frames]
                broadcast_metadata.video = Video(
                    convo_video=ConvoVideo(
                        frames=frames,
                        subtitles=None,
                        duration=broadcast_content.duration,
                        total_duration=broadcast_content.total_duration,
                    )
                )
            Metrics.counter("media_loader.hydrate_broadcast_success.count").add(
                1, attributes=cls._metrics_attributes()
            )
        except Exception:
            logger.error(
                f"failed to download broadcast {broadcast_metadata.broadcast_id}, error: {traceback.format_exc()}"
            )
            Metrics.counter("media_loader.hydrate_broadcast_failed.count").add(
                1, attributes=cls._metrics_attributes()
            )

    @classmethod
    async def fetch_video_subtitles(cls, media_id: str) -> list[str] | None:
        Metrics.counter("media_loader.fetch_video_subtitles.count").add(
            1, attributes=cls._metrics_attributes()
        )
        res = await cls.strato_video_subtitle.fetch(media_id)
        if not res:
            return None
        return [item.subtitle for item in res]

    @classmethod
    async def construct_convo_video(
        cls,
        video_bytes: bytes,
        subtitles: list[str] | None,
        is_main_post: bool = False,
        is_high_fav: bool = False,
        enable_clahe_enhancement: bool = False,
        enable_motion_reveal: bool = False,
        enable_general_overlay: bool = False,
        max_duration: float | None = None,
        key_frames_ranking: RankingQuery | None = None,
    ) -> ConvoVideo:
        video_max_frames = grox_config.media_hydration.video_max_frames_light
        video_tile_size = grox_config.media_hydration.video_tile_size
        if is_main_post:
            if is_high_fav:
                video_max_frames = grox_config.media_hydration.deluxe_video_max_frames
                video_tile_size = grox_config.media_hydration.deluxe_video_tile_size
            else:
                video_max_frames = grox_config.media_hydration.video_max_frames
        if grox_config.media_hydration.use_key_frames:
            video_max_frames = grox_config.media_hydration.key_frames_video_max_frames
        logger.info(
            f"video config video_tile_size {video_tile_size}, video_max_frames {video_max_frames}"
        )
        video_data = await VideoFramesExtractor.extract_frames(
            video_bytes,
            video_max_frames,
            video_tile_size,
            enable_clahe=enable_clahe_enhancement,
            include_combined_video_bytes=False,
            enable_motion_reveal=enable_motion_reveal,
            enable_general_overlay=enable_general_overlay,
            max_duration=max_duration,
            sharp_frames=grox_config.media_hydration.video_sharp_frames,
            even_sampling=grox_config.media_hydration.video_even_sampling,
            sharp_extra_frame_seconds=grox_config.media_hydration.video_sharp_extra_frame_seconds
            if is_main_post
            else None,
            sharp_max_frames=grox_config.media_hydration.video_sharp_max_frames,
        )
        times = [frame.time_sec for frame in video_data.frames]
        frames = [frame.frame for frame in video_data.frames]
        duration = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 1.0
        if video_data.total_duration is not None:
            total_duration = video_data.total_duration
        else:
            total_duration = times[-1] if times else duration
        if subtitles:
            try:
                subtitles = SubtitleAligner(subtitles).align(
                    times, max_time=max_duration
                )
            except Exception:
                logger.warning(
                    f"failed to align video subtitles, error: {traceback.format_exc()}"
                )
                Metrics.counter("media_loader.align_video_subtitles_failed.count").add(
                    1, attributes=cls._metrics_attributes()
                )
                subtitles = None

        if subtitles:
            Metrics.counter("media_loader.subtitles_found.count").add(
                1, attributes=cls._metrics_attributes()
            )
        else:
            Metrics.counter("media_loader.subtitles_not_found.count").add(
                1, attributes=cls._metrics_attributes()
            )

        if video_data.motion_reveal_frames:
            Metrics.counter("media_loader.motion_reveal_built.count").add(
                1, attributes=cls._metrics_attributes()
            )
        elif enable_motion_reveal:
            Metrics.counter("media_loader.motion_reveal_skipped.count").add(
                1, attributes=cls._metrics_attributes()
            )

        if video_data.general_overlay_frames:
            Metrics.counter("media_loader.general_overlay_built.count").add(
                1, attributes=cls._metrics_attributes()
            )
        elif enable_general_overlay:
            Metrics.counter("media_loader.general_overlay_skipped.count").add(
                1, attributes=cls._metrics_attributes()
            )

        shot_key_frames, ranked_key_frames = [], []
        if grox_config.media_hydration.use_key_frames:
            shot_key_frames, ranked_key_frames = await cls._key_frames(
                video_bytes, video_tile_size, key_frames_ranking
            )
            if not frames and not shot_key_frames and not ranked_key_frames:
                raise ValueError(
                    "no sampled frames, shot key frames or ranked key frames"
                )

        return ConvoVideo(
            frames=frames,
            subtitles=subtitles,
            duration=duration,
            total_duration=total_duration,
            is_deluxe_target=is_main_post and is_high_fav,
            motion_reveal_frames=video_data.motion_reveal_frames,
            general_overlay_frames=video_data.general_overlay_frames,
            general_overlay_labels=video_data.general_overlay_labels,
            shot_key_frames=shot_key_frames,
            ranked_key_frames=ranked_key_frames,
            sharp_frames=[frame.frame for frame in video_data.sharp_frames],
            sharp_frames_extra=video_data.sharp_frames_extra,
        )

    @classmethod
    async def _key_frames(
        cls, video_bytes: bytes, tile_size: int, ranking: RankingQuery | None
    ) -> tuple[list[bytes], list[bytes]]:
        cfg = grox_config.media_hydration
        shot_key_frames: list[bytes] = []
        frames_label = "error"
        try:
            shot_key_frames = await ShotKeyFramesExtractor.extract(
                video_bytes,
                window_sec=cfg.shot_key_frames_window_seconds,
                max_fps=cfg.shot_key_frames_max_fps,
                max_key_frames=cfg.shot_key_frames_max,
                tile_size=tile_size,
            )
            frames_label = str(len(shot_key_frames))
        except Exception:
            logger.warning(f"shot key frames failed: {traceback.format_exc()}")
        Metrics.counter("media_loader.key_frames.count").add(
            1, attributes={**cls._metrics_attributes(), "frames": frames_label}
        )
        ranked_key_frames: list[bytes] = []
        if ranking is not None and cfg.embedding_ranked_key_frames:
            try:
                ranked_key_frames = await EmbeddingRankedKeyFrames.select(
                    video_bytes, tile_size, ranking
                )
                outcome = "ok" if ranked_key_frames else "no_frames"
            except Exception:
                logger.warning(
                    f"embedding-ranked key frames failed: {traceback.format_exc()}"
                )
                outcome = "error"
            Metrics.counter("media_loader.embedding_ranked_key_frames.count").add(
                1,
                attributes={
                    **cls._metrics_attributes(),
                    "query": ranking.name,
                    "outcome": outcome,
                },
            )
        return shot_key_frames, ranked_key_frames
