use super::client_switches::ViewerRecipient;
use crate::metrics::families::{
    LIMITED_ACTIONS_COPY_DRIFT_CHECKS, LIMITED_ACTIONS_COPY_KEYS, LIMITED_ACTIONS_POLICY_MISSES,
};
use crate::metrics::Metrics;
use crate::models::{LimitedActionType, LimitedEngagementReason, RequestViewer};
use anyhow::Context;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use xai_feature_switches::FeatureSwitches;
use xai_stringcenter::{StringCenter, DEFAULT_LANGUAGE};
use xai_visibility_filtering::graphql_results::translate;

const BUNDLE_PATH: &str = "/config/stringcenter/visibility-ltd-actions.json";
const PINNED_METADATA_PATH: &str = "/config/stringcenter/_BUNDLE_METADATA.json";
const LIVE_METADATA_DIR: &str = "/usr/local/config/stringcenter/bundles/visibility-ltd-actions";

const LIMITED_ACTIONS_KEY: &str = "limited_actions_policy_limited_actions";
const COPY_NAMESPACE_KEY: &str = "limited_actions_policy_copy_namespace";
const PROMPT_TYPE_KEY: &str = "limited_actions_policy_prompt_type";
const LEARN_MORE_URL_KEY: &str = "limited_actions_policy_prompt_learn_more_url";

const GENERIC_SUBTEXT_NAMESPACES: [&str; 2] = ["BlockedViewer", "ReadonlyViewer"];
const KEY_CAPACITY: usize = 64;
pub(crate) const LEARN_MORE_PLACEHOLDER: &str = "learnmore";

#[derive(Clone, Copy, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum Missing {
    Actions,
    Copy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LimitedAction {
    pub(crate) action_type: LimitedActionType,
    pub(crate) prompt: Option<Prompt>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Prompt {
    pub(crate) headline: String,
    pub(crate) subtext: String,
    pub(crate) kind: PromptKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PromptKind {
    Basic,
    SeeConversation,
    LearnMore {
        link_text: &'static str,
        url: String,
    },
}

pub(crate) struct LimitedActionsCopy {
    bundle: StringCenter,
}

struct PromptCopy<'a> {
    namespace: &'a str,
    kind: PromptKind,
}

pub(crate) struct DriftCheck {
    pinned_hash: String,
    live_metadata: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum Drift {
    Match,
    Mismatch,
    Unreadable,
}

#[derive(Deserialize)]
struct BundleMetadata {
    bundle_hash: String,
}

fn bundle_hash(path: &Path) -> anyhow::Result<String> {
    let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
    Ok(serde_json::from_slice::<BundleMetadata>(&bytes)?.bundle_hash)
}

impl LimitedActionsCopy {
    #[expect(
        clippy::expect_used,
        reason = "startup fail-fast: the image carries the bundle, so a load failure is a build bug"
    )]
    pub(crate) fn load_baked(datacenter: &str, metrics: &Metrics) -> (Self, DriftCheck) {
        let (copy, drift) = Self::load(
            Path::new(BUNDLE_PATH),
            Path::new(PINNED_METADATA_PATH),
            Path::new(LIVE_METADATA_DIR)
                .join(datacenter)
                .join("_BUNDLE_METADATA.json"),
        )
        .expect("the image's limited-actions copy loads");
        metrics.set(&LIMITED_ACTIONS_COPY_KEYS, [], copy.bundle.len() as f64);
        (copy, drift)
    }

    fn load(
        bundle: &Path,
        pinned_metadata: &Path,
        live_metadata: PathBuf,
    ) -> anyhow::Result<(Self, DriftCheck)> {
        let bundle =
            StringCenter::from_file(bundle).with_context(|| bundle.display().to_string())?;
        let drift = DriftCheck {
            pinned_hash: bundle_hash(pinned_metadata)?,
            live_metadata,
        };
        Ok((Self { bundle }, drift))
    }

    fn prompts<'p>(
        &'p self,
        copy: &'p PromptCopy<'p>,
        language: &'p str,
        country: Option<&'p str>,
    ) -> impl FnMut(LimitedActionType) -> Option<Prompt> + 'p {
        let namespace = copy.namespace;
        let mut key = String::with_capacity(KEY_CAPACITY);
        let shared_subtext = GENERIC_SUBTEXT_NAMESPACES.contains(&namespace).then(|| {
            self.bundle.get(
                key_in(&mut key, [namespace, "_GenericSubtext"]),
                language,
                country,
            )
        });
        move |action| {
            let action_key: &'static str = action.into();
            let headline = self.bundle.get(
                key_in(&mut key, [namespace, "_", action_key, "_Headline"]),
                language,
                country,
            )?;
            let subtext = match &shared_subtext {
                Some(subtext) => subtext.clone()?,
                None => self.bundle.get(
                    key_in(&mut key, [namespace, "_", action_key, "_Subtext"]),
                    language,
                    country,
                )?,
            };
            Some(Prompt {
                headline,
                subtext: match copy.kind {
                    PromptKind::LearnMore { .. } => {
                        format!("{subtext} {{{LEARN_MORE_PLACEHOLDER}}}")
                    }
                    PromptKind::Basic | PromptKind::SeeConversation => subtext,
                },
                kind: copy.kind.clone(),
            })
        }
    }

    #[cfg(test)]
    pub(crate) fn from_json(json: &str) -> Self {
        Self {
            bundle: StringCenter::from_json(json.as_bytes()).unwrap(),
        }
    }
}

fn key_in<'k, const N: usize>(key: &'k mut String, parts: [&str; N]) -> &'k str {
    key.clear();
    key.extend(parts);
    key
}

impl<'a> PromptCopy<'a> {
    fn from_switches(
        namespace: Option<&'a str>,
        prompt_type: Option<&str>,
        learn_more_url: Option<&str>,
        language: &str,
    ) -> Option<Self> {
        if namespace == Some("NoCopy") {
            return None;
        }
        Some(Self {
            namespace: namespace.unwrap_or("Default"),
            kind: match learn_more_url.filter(|url| !url.is_empty()) {
                _ if prompt_type == Some("cta") => PromptKind::SeeConversation,
                Some(url) => PromptKind::LearnMore {
                    link_text: translate("learn_more_link", language).unwrap_or("Learn more"),
                    url: url.to_string(),
                },
                None => PromptKind::Basic,
            },
        })
    }
}

impl DriftCheck {
    pub(crate) fn run(&self, metrics: &Metrics) -> Drift {
        let drift = match bundle_hash(&self.live_metadata) {
            Ok(live) if live == self.pinned_hash => Drift::Match,
            Ok(_) => Drift::Mismatch,
            Err(_) => Drift::Unreadable,
        };
        metrics.count(&LIMITED_ACTIONS_COPY_DRIFT_CHECKS, [drift.into()], 1);
        drift
    }
}

#[derive(Default)]
pub(crate) struct LimitedActionsPolicies {
    policies: Vec<(LimitedEngagementReason, Vec<LimitedAction>)>,
    language: Option<String>,
}

impl LimitedActionsPolicies {
    pub(super) fn resolve(
        feature_switches: &FeatureSwitches,
        copy: &LimitedActionsCopy,
        viewer: &RequestViewer,
        reasons: impl IntoIterator<Item = LimitedEngagementReason>,
        metrics: &Metrics,
        logs_impressions: bool,
    ) -> Self {
        let language = viewer
            .context()
            .map(|context| context.request_language_code.as_str())
            .filter(|language| !language.is_empty())
            .map(str::to_ascii_lowercase);
        let request_language = language.as_deref().unwrap_or(DEFAULT_LANGUAGE);
        let mut policies: Vec<(LimitedEngagementReason, Vec<LimitedAction>)> = Vec::new();
        let count = |reason: LimitedEngagementReason, missing: Missing| {
            metrics.count(
                &LIMITED_ACTIONS_POLICY_MISSES,
                [reason.into(), missing.into()],
                1,
            );
        };
        let mut base_recipient: Option<ViewerRecipient<'_>> = None;
        for reason in reasons {
            if policies.iter().any(|(held, _)| *held == reason) {
                continue;
            }
            let reason_recipient = base_recipient.get_or_insert_with(|| {
                ViewerRecipient::new(viewer).with_language(language.as_deref())
            });
            reason_recipient.set_reason(reason);
            let results = feature_switches.match_recipient(reason_recipient);
            let names = if logs_impressions
                && results
                    .matched_experiments_for_param(LIMITED_ACTIONS_KEY)
                    .is_some()
            {
                results.get_array(LIMITED_ACTIONS_KEY)
            } else {
                results.get_array_no_impression(LIMITED_ACTIONS_KEY)
            }
            .map_or(&[][..], Vec::as_slice);
            let mut action_types = names
                .iter()
                .filter_map(|name| LimitedActionType::from_snake(name.as_str()?))
                .peekable();
            if action_types.peek().is_none() {
                count(reason, Missing::Actions);
                policies.push((reason, Vec::new()));
                continue;
            }
            let prompt_copy = PromptCopy::from_switches(
                results.get_string_no_impression(COPY_NAMESPACE_KEY),
                results.get_string_no_impression(PROMPT_TYPE_KEY),
                results.get_string_no_impression(LEARN_MORE_URL_KEY),
                request_language,
            );
            let mut prompts = prompt_copy.as_ref().map(|prompt_copy| {
                copy.prompts(prompt_copy, request_language, viewer.country_code())
            });
            let mut actions = Vec::with_capacity(names.len());
            actions.extend(action_types.map(|action_type| LimitedAction {
                action_type,
                prompt: prompts.as_mut().and_then(|prompts| prompts(action_type)),
            }));
            if prompt_copy.is_some() && actions.iter().any(|action| action.prompt.is_none()) {
                count(reason, Missing::Copy);
            }
            policies.push((reason, actions));
        }
        Self { policies, language }
    }

    pub(crate) fn language(&self) -> &str {
        self.language.as_deref().unwrap_or(DEFAULT_LANGUAGE)
    }

    pub(crate) fn actions(&self, reason: LimitedEngagementReason) -> &[LimitedAction] {
        self.policies
            .iter()
            .find(|(held, _)| *held == reason)
            .map_or(&[], |(_, actions)| actions)
    }

    #[cfg(test)]
    pub(crate) fn for_tests(
        policies: Vec<(LimitedEngagementReason, Vec<LimitedActionType>)>,
    ) -> Self {
        let unprompted = |action_type| LimitedAction {
            action_type,
            prompt: None,
        };
        Self {
            policies: policies
                .into_iter()
                .map(|(reason, types)| (reason, types.into_iter().map(unprompted).collect()))
                .collect(),
            language: None,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::models::RequestFacts;
    use crate::params::{ClientSwitches, SwitchEngines};
    use arc_swap::ArcSwap;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use xai_feature_switches::FeatureSwitches;
    use LimitedEngagementReason::{
        BlockedViewer, CommunityTweetCommunityDeleted, CommunityTweetCommunityNotFound,
        CommunityTweetCommunitySuspended, CommunityTweetHidden, CommunityTweetMemberRemoved,
        CommunityTweetViewerRemoved, ConversationControl, DynamicProductAd, LocalTweet,
        NonCompliant, ReadonlyViewer, RootAuthorBlockedViewer, StaleTweet,
    };

    pub(crate) const BUNDLE: &str = r#"[
  {"string_key": "LimitedReplies_Reply_Headline", "current_variant": "Who can reply?",
   "instructions_v2": []},
  {"string_key": "LimitedReplies_Reply_Subtext", "current_variant": "Only some accounts can reply.",
   "instructions_v2": [{"type": "by_language", "by_language": {
     "ja": [{"type": "raw_string", "raw_string": "一部のアカウントのみが返信できます。"}]}}]},
  {"string_key": "BlockedViewer_Like_Headline", "current_variant": "Why can’t you like this?",
   "instructions_v2": [{"type": "by_language", "by_language": {
     "ja": [{"type": "raw_string", "raw_string": "いいねできない理由"}]}}]},
  {"string_key": "BlockedViewer_GenericSubtext",
   "current_variant": "This author has blocked you, so you can't perform this action",
   "instructions_v2": [{"type": "by_language", "by_language": {
     "ja": [{"type": "raw_string", "raw_string": "この作成者はあなたをブロックしているため、この操作を実行できません"}]}}]},
  {"string_key": "Default_Reply_Headline", "current_variant": "You cannot reply",
   "instructions_v2": [{"type": "by_language", "by_language": {
     "ja": [{"type": "raw_string", "raw_string": "返信できません"}]}}]},
  {"string_key": "Default_Reply_Subtext", "current_variant": "You cannot reply this post",
   "instructions_v2": [{"type": "by_language", "by_language": {
     "ja": [{"type": "raw_string", "raw_string": "このポストには返信できません"}]}}]}
]"#;

    #[test]
    fn prompts_follow_the_scala_key_scheme_and_prompt_types_in_en_and_ja() {
        use LimitedActionType as T;
        let copy = LimitedActionsCopy::from_json(BUNDLE);
        let prompt_copy = |namespace, prompt_type, url| {
            PromptCopy::from_switches(namespace, prompt_type, url, "en").unwrap()
        };
        let limited_replies = prompt_copy(Some("LimitedReplies"), Some("cta"), Some(""));
        let blocked = prompt_copy(Some("BlockedViewer"), None, Some(""));
        let default = prompt_copy(None, Some("unknown"), None);
        let learn_more = prompt_copy(None, None, Some("https://example.com/rules"));
        let learn_more_ja =
            PromptCopy::from_switches(None, None, Some("https://example.com/rules"), "ja").unwrap();
        let prompt = |headline: &str, subtext: &str, kind| {
            Some(Prompt {
                headline: headline.to_owned(),
                subtext: subtext.to_owned(),
                kind,
            })
        };
        let see_conversation =
            |headline, subtext| prompt(headline, subtext, PromptKind::SeeConversation);
        let basic = |headline, subtext| prompt(headline, subtext, PromptKind::Basic);
        let learn_more_link = |link_text| PromptKind::LearnMore {
            link_text,
            url: "https://example.com/rules".to_string(),
        };
        let cases = [
            (
                T::Reply,
                &limited_replies,
                "ja",
                see_conversation("Who can reply?", "一部のアカウントのみが返信できます。"),
            ),
            (
                T::Reply,
                &limited_replies,
                "en",
                see_conversation("Who can reply?", "Only some accounts can reply."),
            ),
            (
                T::Reply,
                &limited_replies,
                "JA-jp",
                see_conversation("Who can reply?", "一部のアカウントのみが返信できます。"),
            ),
            (
                T::Like,
                &blocked,
                "ja",
                basic(
                    "いいねできない理由",
                    "この作成者はあなたをブロックしているため、この操作を実行できません",
                ),
            ),
            (
                T::Like,
                &blocked,
                "en",
                basic(
                    "Why can’t you like this?",
                    "This author has blocked you, so you can't perform this action",
                ),
            ),
            (
                T::Reply,
                &default,
                "ja",
                basic("返信できません", "このポストには返信できません"),
            ),
            (
                T::Reply,
                &learn_more,
                "en",
                prompt(
                    "You cannot reply",
                    "You cannot reply this post {learnmore}",
                    learn_more_link("Learn more"),
                ),
            ),
            (
                T::Reply,
                &learn_more_ja,
                "ja",
                prompt(
                    "返信できません",
                    "このポストには返信できません {learnmore}",
                    learn_more_link("詳細はこちら"),
                ),
            ),
            (T::Reply, &blocked, "en", None),
            (T::Like, &limited_replies, "en", None),
        ];
        for (action, prompt_copy, language, expected) in cases {
            assert_eq!(
                copy.prompts(prompt_copy, language, None)(action),
                expected,
                "{action:?} {} {language}",
                prompt_copy.namespace
            );
        }
        assert!(PromptCopy::from_switches(Some("NoCopy"), Some("cta"), None, "en").is_none());
    }

    #[test]
    fn startup_loads_the_bundle_and_the_drift_check_compares_the_published_hash() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, contents: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, contents).unwrap();
            path
        };
        let bundle = write("bundle.json", BUNDLE);
        let pinned = write("pinned.json", r#"{"bundle_hash": "aaaa"}"#);
        let live = dir.path().join("live.json");
        let (copy, drift) = LimitedActionsCopy::load(&bundle, &pinned, live.clone()).unwrap();
        assert_eq!(copy.bundle.len(), 6);
        assert_eq!(drift.run(&Metrics::none()), Drift::Unreadable);
        write("live.json", r#"{"bundle_hash": "aaaa"}"#);
        assert_eq!(drift.run(&Metrics::none()), Drift::Match);
        write("live.json", r#"{"bundle_hash": "bbbb"}"#);
        assert_eq!(drift.run(&Metrics::none()), Drift::Mismatch);
        write("live.json", "{");
        assert_eq!(drift.run(&Metrics::none()), Drift::Unreadable);

        let missing = dir.path().join("missing.json");
        assert!(LimitedActionsCopy::load(&missing, &pinned, live.clone()).is_err());
        assert!(LimitedActionsCopy::load(&bundle, &missing, live.clone()).is_err());
        let corrupt = write("corrupt.json", "[{");
        assert!(LimitedActionsCopy::load(&corrupt, &pinned, live).is_err());
    }

    #[test]
    fn the_image_layer_ships_the_paths_startup_loads() {
        let build = std::fs::read_to_string(crate::pinned::crate_path("BUILD.bazel")).unwrap();
        for loaded in [BUNDLE_PATH, PINNED_METADATA_PATH] {
            assert!(build.contains(&format!("\"{loaded}\": ")), "{loaded}");
        }
    }

    fn copy_naming_namespaces<'a>(
        policies: impl IntoIterator<Item = (&'a str, &'a [LimitedActionType])>,
    ) -> LimitedActionsCopy {
        let mut keys = BTreeMap::new();
        for (namespace, actions) in policies {
            keys.insert(format!("{namespace}_GenericSubtext"), namespace);
            for action in actions {
                keys.insert(format!("{namespace}_{action:?}_Headline"), namespace);
                keys.insert(format!("{namespace}_{action:?}_Subtext"), namespace);
            }
        }
        let entries: Vec<String> = keys
            .iter()
            .map(|(key, namespace)| {
                format!(
                    r#"{{"string_key": "{key}", "current_variant": "{namespace}", "instructions_v2": []}}"#
                )
            })
            .collect();
        LimitedActionsCopy::from_json(&format!("[{}]", entries.join(",")))
    }

    #[test]
    fn each_reason_resolves_its_policy_from_the_scala_file() {
        use LimitedActionType as T;
        let community_unavailable = vec![
            T::AddToBookmarks,
            T::AddToMoment,
            T::Embed,
            T::Follow,
            T::HideCommunityTweet,
            T::Like,
            T::ListsAddRemove,
            T::MuteConversation,
            T::PinToProfile,
            T::QuoteTweet,
            T::React,
            T::RemoveFromCommunity,
            T::Reply,
            T::Retweet,
            T::SendViaDm,
            T::ShareTweetVia,
            T::ViewHiddenReplies,
            T::ViewTweetActivity,
            T::VoteOnPoll,
        ];
        let community_hidden = community_unavailable
            .iter()
            .copied()
            .filter(|action| *action != T::RemoveFromCommunity)
            .collect();
        let expected = [
            (
                NonCompliant,
                Some("NonCompliant"),
                vec![
                    T::Reply,
                    T::Retweet,
                    T::Like,
                    T::React,
                    T::SendViaDm,
                    T::AddToBookmarks,
                    T::AddToMoment,
                    T::PinToProfile,
                    T::ViewTweetActivity,
                    T::ShareTweetVia,
                    T::CopyLink,
                ],
            ),
            (ConversationControl, Some("LimitedReplies"), vec![T::Reply]),
            (
                BlockedViewer,
                Some("BlockedViewer"),
                vec![
                    T::Reply,
                    T::Retweet,
                    T::QuoteTweet,
                    T::Like,
                    T::React,
                    T::SendViaDm,
                    T::AddToBookmarks,
                    T::AddToMoment,
                    T::PinToProfile,
                    T::ShareTweetVia,
                    T::Follow,
                    T::ListsAddRemove,
                    T::Embed,
                    T::CopyLink,
                    T::VoteOnPoll,
                    T::ShowRetweetActionMenu,
                    T::ReplyDownVote,
                    T::EditTweet,
                    T::Highlight,
                ],
            ),
            (
                RootAuthorBlockedViewer,
                Some("BlockedViewer"),
                vec![T::Reply],
            ),
            (
                ReadonlyViewer,
                Some("ReadonlyViewer"),
                vec![
                    T::AddToBookmarks,
                    T::AddToMoment,
                    T::Embed,
                    T::HideCommunityTweet,
                    T::Like,
                    T::ListsAddRemove,
                    T::PinToProfile,
                    T::QuoteTweet,
                    T::React,
                    T::Reply,
                    T::Retweet,
                    T::VoteOnPoll,
                    T::EditTweet,
                    T::Highlight,
                ],
            ),
            (
                StaleTweet,
                None,
                vec![
                    T::Reply,
                    T::Retweet,
                    T::QuoteTweet,
                    T::Like,
                    T::React,
                    T::SendViaDm,
                    T::AddToBookmarks,
                    T::ShareTweetVia,
                    T::AddToMoment,
                    T::Embed,
                    T::HideCommunityTweet,
                    T::PinToProfile,
                    T::ViewTweetActivity,
                    T::VoteOnPoll,
                    T::CopyLink,
                ],
            ),
            (
                CommunityTweetHidden,
                Some("CommunityHidden"),
                community_hidden,
            ),
            (
                CommunityTweetMemberRemoved,
                Some("Default"),
                community_unavailable.clone(),
            ),
            (
                CommunityTweetCommunityNotFound,
                Some("Default"),
                community_unavailable.clone(),
            ),
            (
                CommunityTweetCommunityDeleted,
                Some("Default"),
                vec![T::HideCommunityTweet, T::RemoveFromCommunity],
            ),
            (
                CommunityTweetCommunitySuspended,
                Some("Default"),
                community_unavailable,
            ),
            (
                CommunityTweetViewerRemoved,
                Some("ViewerIsRemovedFromCommunity"),
                vec![T::Reply, T::PinToProfile],
            ),
            (
                DynamicProductAd,
                None,
                vec![
                    T::Reply,
                    T::Retweet,
                    T::QuoteTweet,
                    T::ShareTweetVia,
                    T::SendViaDm,
                    T::CopyLink,
                    T::AddToBookmarks,
                    T::Like,
                ],
            ),
            (LocalTweet, Some("LocalPost"), vec![T::Retweet, T::Reply]),
        ];
        let copy = copy_naming_namespaces(
            expected
                .iter()
                .filter_map(|(_, namespace, actions)| Some(((*namespace)?, actions.as_slice()))),
        );
        let (metrics, recording) = Metrics::recording();
        let switches = ClientSwitches::for_tests_with(copy);
        let policies = switches.limited_actions_policies(
            RequestFacts::default().viewer(),
            expected.iter().map(|(reason, _, _)| *reason),
            &metrics,
        );
        for (reason, namespace, actions) in expected {
            let resolved = policies.actions(reason);
            let action_types: Vec<LimitedActionType> =
                resolved.iter().map(|action| action.action_type).collect();
            assert_eq!(action_types, actions, "{reason:?}");
            for action in resolved {
                assert_eq!(
                    action
                        .prompt
                        .as_ref()
                        .map(|prompt| prompt.headline.as_ref()),
                    namespace,
                    "{reason:?} {:?}",
                    action.action_type
                );
            }
        }
        let counted = recording.take(&LIMITED_ACTIONS_POLICY_MISSES.family);
        assert!(counted.is_empty(), "{counted:?}");
    }

    #[test]
    fn a_reason_without_a_known_action_has_no_policy_and_counts_once() {
        const POLICY: &str = r#"
limited_actions_policy:
  parameters:
    limited_actions_policy_limited_actions: {type: array, default: []}
  rules:
  - query: "[$LimitedEngagementReason eq limited_replies]"
    values:
      limited_actions_policy_limited_actions: ["reply"]
  - query: "[$LimitedEngagementReason eq blocked_viewer]"
    values:
      limited_actions_policy_limited_actions: ["no_such_action"]
"#;
        let switches = ClientSwitches::new(
            Arc::new(ArcSwap::from_pointee(SwitchEngines {
                visibility: FeatureSwitches::null().unwrap(),
                limited_actions: FeatureSwitches::load_string(POLICY).unwrap(),
            })),
            LimitedActionsCopy::from_json("[]"),
        );
        let (metrics, recording) = Metrics::recording();
        let policies = switches.limited_actions_policies(
            RequestFacts::default().viewer(),
            [StaleTweet, ConversationControl, BlockedViewer, StaleTweet],
            &metrics,
        );
        assert_eq!(
            policies.actions(ConversationControl),
            [LimitedAction {
                action_type: LimitedActionType::Reply,
                prompt: None,
            }]
        );
        assert!(policies.actions(StaleTweet).is_empty());
        assert!(policies.actions(BlockedViewer).is_empty());
        let missing = |reason: &str, missing: &str| {
            format!("vf_limited_actions_policy_misses{{reason={reason},missing={missing}}} 1")
        };
        let counted: Vec<String> = recording
            .take(&LIMITED_ACTIONS_POLICY_MISSES.family)
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            counted,
            [
                missing("stale_tweet", "actions"),
                missing("conversation_control", "copy"),
                missing("blocked_viewer", "actions"),
            ]
        );
    }
}
