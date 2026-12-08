use anyhow::{Result, anyhow, bail};
use thrift::protocol::{
    TFieldIdentifier, TInputProtocol, TListIdentifier, TOutputProtocol, TSerializable,
    TSetIdentifier, TStructIdentifier, TType,
};
use xai_strato::strato_thrift::{StratoResult, strato_decode};
use xai_strato::{Bytes, MValCodec, StratoGrpc};
use xai_twittercontext_proto::TwitterContextViewer;

const FETCH: &str = "fetch";

pub(crate) async fn fetch(grpc: &StratoGrpc, column: &str, key: Vec<u8>) -> Result<Bytes> {
    fetch_each(grpc, [(column, key)], None)
        .await
        .into_iter()
        .next()
        .unwrap_or_else(|| Err(anyhow!("No results returned from Strato")))
}

pub(crate) async fn fetch_each(
    grpc: &StratoGrpc,
    keys: impl IntoIterator<Item = (&str, Vec<u8>)>,
    viewer_id: Option<u64>,
) -> Vec<Result<Bytes>> {
    let calls = keys
        .into_iter()
        .map(|(column, key)| (column, FETCH, [key]))
        .collect();
    let viewer = viewer_id.map(|user_id| TwitterContextViewer {
        user_id: user_id.cast_signed(),
        ..Default::default()
    });
    grpc.batch_call(calls, viewer.as_ref()).await
}

pub(crate) fn decode<T: TSerializable>(bytes: &[u8]) -> Result<Option<T>> {
    row(strato_decode(bytes)?)
}

pub(crate) fn row<T>(result: StratoResult<T>) -> Result<Option<T>> {
    match result {
        StratoResult::Ok { value, .. } => Ok(value),
        StratoResult::Err { code, message } => bail!("Strato error (code {code}): {message}"),
    }
}

pub(crate) fn decode_only(name: &str) -> thrift::Error {
    thrift::new_protocol_error(
        thrift::ProtocolErrorKind::NotImplemented,
        format!("{name} is decode-only"),
    )
}

pub(crate) struct ThriftWriter<'a>(&'a mut dyn TOutputProtocol);

impl ThriftWriter<'_> {
    #[expect(
        clippy::unwrap_used,
        reason = "`xai_strato::encode` writes into an in-memory Vec, which cannot fail"
    )]
    pub(crate) fn write_struct(
        proto: &mut dyn TOutputProtocol,
        body: impl FnOnce(&mut ThriftWriter<'_>),
    ) {
        proto
            .write_struct_begin(&TStructIdentifier::new(""))
            .unwrap();
        body(&mut ThriftWriter(proto));
        proto.write_field_stop().unwrap();
        proto.write_struct_end().unwrap();
    }

    #[expect(
        clippy::unwrap_used,
        reason = "`xai_strato::encode` writes into an in-memory Vec, which cannot fail"
    )]
    fn field(&mut self, id: i16, kind: TType, body: impl FnOnce(&mut Self)) {
        self.0
            .write_field_begin(&TFieldIdentifier::new("", kind, id))
            .unwrap();
        body(self);
        self.0.write_field_end().unwrap();
    }

    #[expect(
        clippy::unwrap_used,
        reason = "`xai_strato::encode` writes into an in-memory Vec, which cannot fail"
    )]
    pub(crate) fn i64(&mut self, id: i16, value: i64) {
        self.field(id, TType::I64, |w| w.0.write_i64(value).unwrap());
    }

    #[expect(
        clippy::unwrap_used,
        reason = "`xai_strato::encode` writes into an in-memory Vec, which cannot fail"
    )]
    pub(crate) fn bool(&mut self, id: i16, value: bool) {
        self.field(id, TType::Bool, |w| w.0.write_bool(value).unwrap());
    }

    #[expect(
        clippy::unwrap_used,
        reason = "`xai_strato::encode` writes into an in-memory Vec, which cannot fail"
    )]
    pub(crate) fn i64_list(&mut self, id: i16, values: &[u64]) {
        self.field(id, TType::List, |w| {
            let size = i32::try_from(values.len()).unwrap_or(i32::MAX);
            w.0.write_list_begin(&TListIdentifier::new(TType::I64, size))
                .unwrap();
            for &value in values {
                w.0.write_i64(value.cast_signed()).unwrap();
            }
            w.0.write_list_end().unwrap();
        });
    }

    #[expect(
        clippy::unwrap_used,
        reason = "`xai_strato::encode` writes into an in-memory Vec, which cannot fail"
    )]
    pub(crate) fn i32_list(&mut self, id: i16, values: &[i32]) {
        self.field(id, TType::List, |w| {
            let size = i32::try_from(values.len()).unwrap_or(i32::MAX);
            w.0.write_list_begin(&TListIdentifier::new(TType::I32, size))
                .unwrap();
            for &value in values {
                w.0.write_i32(value).unwrap();
            }
            w.0.write_list_end().unwrap();
        });
    }

    #[expect(
        clippy::unwrap_used,
        reason = "`xai_strato::encode` writes into an in-memory Vec, which cannot fail"
    )]
    pub(crate) fn i32_set(&mut self, id: i16, values: &[i32]) {
        self.field(id, TType::Set, |w| {
            let size = i32::try_from(values.len()).unwrap_or(i32::MAX);
            w.0.write_set_begin(&TSetIdentifier::new(TType::I32, size))
                .unwrap();
            for &value in values {
                w.0.write_i32(value).unwrap();
            }
            w.0.write_set_end().unwrap();
        });
    }

    pub(crate) fn sub_struct(&mut self, id: i16, body: impl FnOnce(&mut ThriftWriter<'_>)) {
        self.field(id, TType::Struct, |w| ThriftWriter::write_struct(w.0, body));
    }
}

pub(crate) trait ToThrift {
    fn write(&self, proto: &mut dyn TOutputProtocol);
}

pub(crate) struct EncodeOnlyCodec<T>(pub(crate) T);

impl<T: ToThrift> MValCodec for EncodeOnlyCodec<T> {
    fn thrift_type() -> TType {
        TType::Struct
    }

    #[expect(clippy::unimplemented, reason = "a key or view is only encoded")]
    fn from_thrift(_proto: &mut dyn TInputProtocol) -> Self {
        unimplemented!("a key or view is only encoded")
    }

    fn to_thrift(&self, proto: &mut dyn TOutputProtocol) {
        self.0.write(proto);
    }
}

#[cfg(test)]
pub(crate) mod answer {
    use thrift::protocol::{
        TBinaryOutputProtocol, TFieldIdentifier, TListIdentifier, TMapIdentifier, TOutputProtocol,
        TSerializable, TSetIdentifier, TStructIdentifier, TType,
    };

    type WriteStruct = Box<dyn Fn(&mut dyn TOutputProtocol)>;

    const MVAL: i16 = 4;
    const OK: i16 = 2556;
    const ERR: i16 = 4421;
    const V: i16 = 118;
    const SOME: i16 = 26900;
    const NONE: i16 = 9048;
    const CODE: i16 = -21011;
    const REASON: i16 = -28092;

        pub(crate) enum Thrift {
        Struct(Vec<(i16, Thrift)>),
        Bool(bool),
        I32(i32),
        I64(i64),
        Str(String),
        List(TType, Vec<Thrift>),
        Set(TType, Vec<Thrift>),
        Map(TType, TType, Vec<(Thrift, Thrift)>),
        Generated(WriteStruct),
        Void,
    }

    impl Thrift {
        pub(crate) fn generated(value: impl TSerializable + 'static) -> Self {
            Self::Generated(Box::new(move |proto| {
                value.write_to_out_protocol(proto).unwrap();
            }))
        }

                pub(crate) fn bytes(&self) -> Vec<u8> {
            let mut bytes = vec![];
            self.write(&mut TBinaryOutputProtocol::new(&mut bytes, false));
            bytes
        }

        fn kind(&self) -> TType {
            match self {
                Self::Struct(_) | Self::Generated(_) => TType::Struct,
                Self::Bool(_) => TType::Bool,
                Self::I32(_) => TType::I32,
                Self::I64(_) => TType::I64,
                Self::Str(_) => TType::String,
                Self::List(..) => TType::List,
                Self::Set(..) => TType::Set,
                Self::Map(..) => TType::Map,
                Self::Void => TType::Void,
            }
        }

        fn write(&self, proto: &mut dyn TOutputProtocol) {
            let len = |len: usize| i32::try_from(len).unwrap();
            match self {
                Self::Struct(fields) => {
                    proto
                        .write_struct_begin(&TStructIdentifier::new(""))
                        .unwrap();
                    for (id, value) in fields {
                        proto
                            .write_field_begin(&TFieldIdentifier::new("", value.kind(), *id))
                            .unwrap();
                        value.write(proto);
                        proto.write_field_end().unwrap();
                    }
                    proto.write_field_stop().unwrap();
                    proto.write_struct_end().unwrap();
                }
                Self::Bool(value) => proto.write_bool(*value).unwrap(),
                Self::I32(value) => proto.write_i32(*value).unwrap(),
                Self::I64(value) => proto.write_i64(*value).unwrap(),
                Self::Str(value) => proto.write_string(value).unwrap(),
                Self::List(kind, values) => {
                    let list = TListIdentifier::new(*kind, len(values.len()));
                    proto.write_list_begin(&list).unwrap();
                    values.iter().for_each(|value| value.write(proto));
                    proto.write_list_end().unwrap();
                }
                Self::Set(kind, values) => {
                    let set = TSetIdentifier::new(*kind, len(values.len()));
                    proto.write_set_begin(&set).unwrap();
                    values.iter().for_each(|value| value.write(proto));
                    proto.write_set_end().unwrap();
                }
                Self::Map(key, value, entries) => {
                    let map = TMapIdentifier::new(*key, *value, len(entries.len()));
                    proto.write_map_begin(&map).unwrap();
                    for (key, value) in entries {
                        key.write(proto);
                        value.write(proto);
                    }
                    proto.write_map_end().unwrap();
                }
                Self::Generated(write) => write(proto),
                Self::Void => {}
            }
        }
    }

    pub(crate) fn found(value: Thrift) -> Vec<u8> {
        ok(Thrift::Struct(vec![(SOME, value)]))
    }

    pub(crate) fn no_row() -> Vec<u8> {
        ok(Thrift::Struct(vec![(NONE, Thrift::Void)]))
    }

    pub(crate) fn strato_error(code: i32, reason: &str) -> Vec<u8> {
        let error = Thrift::Struct(vec![
            (CODE, Thrift::I32(code)),
            (REASON, Thrift::Str(reason.to_owned())),
        ]);
        envelope(ERR, error)
    }

    fn ok(option: Thrift) -> Vec<u8> {
        envelope(OK, Thrift::Struct(vec![(V, option)]))
    }

    fn envelope(arm: i16, value: Thrift) -> Vec<u8> {
        Thrift::Struct(vec![(MVAL, Thrift::Struct(vec![(arm, value)]))]).bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::{Bytes, FETCH, StratoGrpc, StratoResult, fetch, row};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tonic::body::Body;
    use tonic::codegen::http::Request as HttpRequest;
    use tonic::{Request, Response, Status};
    use tower::ServiceExt;
    use tower::util::BoxCloneSyncService;
    use xai_strato::strato_proto::rpc_server::{Rpc, RpcServer};
    use xai_strato::strato_proto::{Issue3, Result as ProtoResult, ResultList, result};

    struct FakeRpc {
        first_error: Option<Status>,
        attempts: Arc<AtomicUsize>,
        results: Vec<ProtoResult>,
    }

    #[tonic::async_trait]
    impl Rpc for FakeRpc {
        async fn issue3(&self, request: Request<Issue3>) -> Result<Response<ResultList>, Status> {
            let calls = &request.get_ref().calls;
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].path, "test/column");
            assert_eq!(calls[0].op, FETCH);
            assert_eq!(calls[0].args, vec![Bytes::from_static(&[1, 2, 3])]);

            let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
            if attempt == 0
                && let Some(status) = &self.first_error
            {
                return Err(status.clone());
            }
            Ok(Response::new(ResultList {
                results: self.results.clone(),
            }))
        }
    }

    fn grpc_for(server: FakeRpc) -> StratoGrpc {
        StratoGrpc::from_boxed_service(BoxCloneSyncService::new(
            ServiceExt::<HttpRequest<Body>>::map_err(
                RpcServer::new(server),
                |never| match never {},
            ),
        ))
    }

    #[test]
    fn an_error_answer_fails_with_its_code_and_message() {
        let error = row::<()>(StratoResult::Err {
            code: 2,
            message: "boom".to_owned(),
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "Strato error (code 2): boom");
    }

    #[tokio::test]
    async fn fetch_retries_once_on_unavailable_and_cancelled() {
        let payload = Bytes::from_static(b"ok");
        for status in [
            Status::unavailable("transient"),
            Status::cancelled("transient"),
        ] {
            let attempts = Arc::new(AtomicUsize::new(0));
            let grpc = grpc_for(FakeRpc {
                first_error: Some(status),
                attempts: Arc::clone(&attempts),
                results: vec![ProtoResult {
                    result_type: Some(result::ResultType::Ok(payload.clone())),
                }],
            });

            let bytes = fetch(&grpc, "test/column", vec![1, 2, 3]).await.unwrap();

            assert_eq!(bytes, payload);
            assert_eq!(attempts.load(Ordering::SeqCst), 2);
        }
    }

    #[tokio::test]
    async fn fetch_errors_when_strato_returns_no_results() {
        let grpc = grpc_for(FakeRpc {
            first_error: None,
            attempts: Arc::new(AtomicUsize::new(0)),
            results: vec![],
        });

        let error = fetch(&grpc, "test/column", vec![1, 2, 3])
            .await
            .unwrap_err();

        assert_eq!(error.to_string(), "No results returned from Strato");
    }
}
