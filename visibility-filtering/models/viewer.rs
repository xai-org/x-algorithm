use crate::models::{PostText, SearchContext};
use crate::rules::RequestExperiments;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, LazyLock};
use strum::VariantArray;
use xai_core_entities::entities::{GizmoduckMutedKeyword, MuteOption, MuteSurface};
use xai_post_text::{TweetTokenizer, UserMutes};
use xai_twittercontext_proto::TwitterContextViewer;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Viewer {
    LoggedIn {
        id: u64,
        profile: ViewerProfile,
        has_age_verified_18_label: bool,
    },
    #[default]
    LoggedOut,
}

impl Viewer {
    pub fn user_id(&self) -> Option<u64> {
        match self {
            Viewer::LoggedIn { id, .. } => Some(*id),
            Viewer::LoggedOut => None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RequestViewer {
    id: Option<u64>,
    country_code: Option<String>,
    context: Option<Arc<TwitterContextViewer>>,
}

impl RequestViewer {
    pub(crate) fn new(raw_id: Option<u64>, country_code: Option<String>) -> Self {
        Self {
            id: raw_id.filter(|&id| id.cast_signed() > 0),
            country_code: country_code.filter(|code| !code.is_empty()),
            context: None,
        }
    }

    pub(crate) fn with_context(raw_id: Option<u64>, context: Option<TwitterContextViewer>) -> Self {
        let country_code = context
            .as_ref()
            .map(|context| context.request_country_code.clone());
        Self {
            context: context.map(Arc::new),
            ..Self::new(raw_id, country_code)
        }
    }

    pub(crate) fn id(&self) -> Option<u64> {
        self.id
    }

    pub(crate) fn country_code(&self) -> Option<&str> {
        self.country_code.as_deref()
    }

    pub(crate) fn context(&self) -> Option<&TwitterContextViewer> {
        self.context.as_deref()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RequestFacts {
    viewer: RequestViewer,
    request_country: Option<String>,
    client_capability: ClientCapability,
    rule_switches: RuleSwitchSet,
    experiments: RequestExperiments,
    search: Option<SearchContext>,
}

impl Default for RequestFacts {
    fn default() -> Self {
        Self::new(RequestViewer::default(), ClientCapability::DEFAULT)
    }
}

impl RequestFacts {
    pub(crate) fn new(viewer: RequestViewer, client_capability: ClientCapability) -> Self {
        Self {
            request_country: viewer.country_code().map(str::to_ascii_lowercase),
            viewer,
            client_capability,
            rule_switches: RuleSwitchSet::DEFAULT_ON,
            experiments: RequestExperiments::default(),
            search: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn logged_in(id: u64) -> Self {
        Self::new(
            RequestViewer::new(Some(id), None),
            ClientCapability::DEFAULT,
        )
    }

    #[must_use]
    pub(crate) fn with_rule_switches(self, rule_switches: RuleSwitchSet) -> Self {
        Self {
            rule_switches,
            ..self
        }
    }

    #[must_use]
    pub(crate) fn with_experiments(self, experiments: RequestExperiments) -> Self {
        Self {
            experiments,
            ..self
        }
    }

    #[must_use]
    pub(crate) fn with_search(self, search: SearchContext) -> Self {
        Self {
            search: Some(search),
            ..self
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_country(self, country_code: &str) -> Self {
        let viewer = RequestViewer {
            context: self.viewer.context,
            ..RequestViewer::new(self.viewer.id, Some(country_code.to_owned()))
        };
        Self::new(viewer, self.client_capability)
            .with_rule_switches(self.rule_switches)
            .with_experiments(self.experiments)
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_client(self, client_capability: ClientCapability) -> Self {
        Self {
            client_capability,
            ..self
        }
    }

    pub(crate) fn viewer(&self) -> &RequestViewer {
        &self.viewer
    }

    pub(crate) fn viewer_id(&self) -> Option<u64> {
        self.viewer.id()
    }

    pub(crate) fn request_country(&self) -> Option<&str> {
        self.request_country.as_deref()
    }

    pub(crate) fn client_capability(&self) -> ClientCapability {
        self.client_capability
    }

    pub(crate) fn rule_switches(&self) -> RuleSwitchSet {
        self.rule_switches
    }

    pub(crate) fn experiments(&self) -> &RequestExperiments {
        &self.experiments
    }

    pub(crate) fn search(&self) -> SearchContext {
        self.search.unwrap_or_default()
    }
}

pub const ADULT_AGE_YEARS: i32 = 18;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewerAge {
    Known(i32),
    NotStated,
    #[default]
    Unknown,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ViewerProfile {
    pub allows_sensitive_media: bool,
    pub viewer_age: ViewerAge,
    pub has_verified_badge: bool,
    pub has_idv_premium: bool,
    pub is_read_only: bool,
    pub account_country_code: Option<String>,
    pub is_suspended: bool,
    pub is_deactivated: bool,
    pub has_uqf_enabled: bool,
    pub mention_filter_is_following: bool,
    pub has_blink_label: bool,
    pub notification_filters: NotificationFilters,
    pub notification_muted_keywords: NotificationMutedKeywords,
    pub home_timeline_muted_keywords: HomeTimelineMutedKeywords,
    pub reply_muted_keywords: ReplyMutedKeywords,
    pub restricted_keywords: RestrictedKeywords,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NotificationFilters {
    pub no_confirmed_email: bool,
    pub no_confirmed_phone: bool,
    pub default_profile_image: bool,
    pub new_users: bool,
    pub not_followed_by: bool,
}

static TOKENIZER: LazyLock<TweetTokenizer> = LazyLock::new(TweetTokenizer::new);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NotificationMutedKeywords(Option<Box<Mutes>>);

#[derive(Clone, Debug)]
struct Mutes {
    from_anyone: UserMutes,
    excluding_followed: UserMutes,
}

impl NotificationMutedKeywords {
    pub fn of(keywords: &[GizmoduckMutedKeyword], restricted_keywords: &[String]) -> Self {
        let (excluding_followed, from_anyone): (Vec<_>, Vec<_>) = keywords
            .iter()
            .filter(|keyword| keyword.mute_surfaces.contains(&MuteSurface::Notifications))
            .partition(|keyword| {
                keyword
                    .mute_options
                    .contains(&MuteOption::ExcludeFollowingAccounts)
            });
        if from_anyone.is_empty() && excluding_followed.is_empty() && restricted_keywords.is_empty()
        {
            return Self(None);
        }
        Self(Some(Box::new(Mutes {
            from_anyone: tokenized(
                from_anyone
                    .iter()
                    .map(|keyword| keyword.keyword.as_str())
                    .chain(restricted_keywords.iter().map(String::as_str)),
            ),
            excluding_followed: tokenized(
                excluding_followed
                    .iter()
                    .map(|keyword| keyword.keyword.as_str()),
            ),
        })))
    }

    pub fn mutes_from_anyone(&self, text: &PostText) -> bool {
        self.0
            .as_ref()
            .is_some_and(|mutes| matches(&mutes.from_anyone, text))
    }

    pub fn mutes_excluding_followed(&self, text: &PostText) -> bool {
        self.0
            .as_ref()
            .is_some_and(|mutes| matches(&mutes.excluding_followed, text))
    }

    pub fn has_from_anyone(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|mutes| !mutes.from_anyone.is_empty())
    }

    pub fn has_excluding_followed(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|mutes| !mutes.excluding_followed.is_empty())
    }

    pub fn is_empty(&self) -> bool {
        !self.has_from_anyone() && !self.has_excluding_followed()
    }
}

#[derive(Clone, Debug, Default)]
pub struct HomeTimelineMutedKeywords(Option<Box<UserMutes>>);

impl HomeTimelineMutedKeywords {
    pub fn of(keywords: &[GizmoduckMutedKeyword]) -> Self {
        let mut home = keywords
            .iter()
            .filter(|keyword| keyword.mute_surfaces.contains(&MuteSurface::HomeTimeline))
            .peekable();
        if home.peek().is_none() {
            return Self(None);
        }
        Self(Some(Box::new(tokenized(
            home.map(|keyword| keyword.keyword.as_str()),
        ))))
    }

    pub fn mutes(&self, text: &PostText) -> bool {
        self.0.as_ref().is_some_and(|mutes| matches(mutes, text))
    }

    pub fn is_empty(&self) -> bool {
        self.0.as_ref().is_none_or(|mutes| mutes.is_empty())
    }
}

impl PartialEq for HomeTimelineMutedKeywords {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_deref().map(UserMutes::phrases) == other.0.as_deref().map(UserMutes::phrases)
    }
}

impl Eq for HomeTimelineMutedKeywords {}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplyMutedKeywords(Option<Box<NamedMutes>>);

#[derive(Clone, Debug)]
struct NamedMutes {
    from_anyone: UserMutes,
    from_anyone_keywords: Vec<String>,
    excluding_followed: UserMutes,
    excluding_followed_keywords: Vec<String>,
}

impl ReplyMutedKeywords {
    pub fn of(keywords: &[GizmoduckMutedKeyword]) -> Self {
        let (excluding_followed, from_anyone): (Vec<_>, Vec<_>) = keywords
            .iter()
            .filter(|keyword| keyword.mute_surfaces.contains(&MuteSurface::TweetReplies))
            .partition(|keyword| {
                keyword
                    .mute_options
                    .contains(&MuteOption::ExcludeFollowingAccounts)
            });
        if from_anyone.is_empty() && excluding_followed.is_empty() {
            return Self(None);
        }
        Self(Some(Box::new(NamedMutes {
            from_anyone: tokenized(from_anyone.iter().map(|keyword| keyword.keyword.as_str())),
            from_anyone_keywords: from_anyone
                .iter()
                .map(|keyword| keyword.keyword.clone())
                .collect(),
            excluding_followed: tokenized(
                excluding_followed
                    .iter()
                    .map(|keyword| keyword.keyword.as_str()),
            ),
            excluding_followed_keywords: excluding_followed
                .iter()
                .map(|keyword| keyword.keyword.clone())
                .collect(),
        })))
    }

    pub fn matched_from_anyone(&self, text: &PostText) -> Option<&str> {
        let mutes = self.0.as_ref()?;
        first_match(&mutes.from_anyone, &mutes.from_anyone_keywords, text)
    }

    pub fn matched_excluding_followed(&self, text: &PostText) -> Option<&str> {
        let mutes = self.0.as_ref()?;
        first_match(
            &mutes.excluding_followed,
            &mutes.excluding_followed_keywords,
            text,
        )
    }

    pub fn has_from_anyone(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|mutes| !mutes.from_anyone.is_empty())
    }

    pub fn has_excluding_followed(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|mutes| !mutes.excluding_followed.is_empty())
    }

    pub fn is_empty(&self) -> bool {
        !self.has_from_anyone() && !self.has_excluding_followed()
    }
}

impl PartialEq for NamedMutes {
    fn eq(&self, other: &Self) -> bool {
        self.from_anyone_keywords == other.from_anyone_keywords
            && self.excluding_followed_keywords == other.excluding_followed_keywords
    }
}

impl Eq for NamedMutes {}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RestrictedKeywords(Option<Box<RestrictedMutes>>);

#[derive(Clone, Debug)]
struct RestrictedMutes(UserMutes);

impl RestrictedKeywords {
    pub fn of(restricted_keywords: &[String]) -> Self {
        if restricted_keywords.is_empty() {
            return Self(None);
        }
        Self(Some(Box::new(RestrictedMutes(tokenized(
            restricted_keywords.iter().map(String::as_str),
        )))))
    }

    pub fn matches(&self, text: &PostText) -> bool {
        self.0.as_ref().is_some_and(|mutes| matches(&mutes.0, text))
    }

    pub fn is_empty(&self) -> bool {
        self.0.as_ref().is_none_or(|mutes| mutes.0.is_empty())
    }
}

impl PartialEq for RestrictedMutes {
    fn eq(&self, other: &Self) -> bool {
        self.0.phrases() == other.0.phrases()
    }
}

impl Eq for RestrictedMutes {}

fn first_match<'a>(mutes: &UserMutes, keywords: &'a [String], text: &PostText) -> Option<&'a str> {
    if mutes.is_empty() {
        return None;
    }
    let index = *mutes.find(&TOKENIZER.tokenize(&text.lossy())).first()?;
    keywords.get(index).map(String::as_str)
}

fn tokenized<'k>(keywords: impl Iterator<Item = &'k str>) -> UserMutes {
    UserMutes::new(
        keywords
            .map(|keyword| TOKENIZER.tokenize(keyword))
            .collect(),
    )
}

fn matches(mutes: &UserMutes, text: &PostText) -> bool {
    !mutes.is_empty() && mutes.matches(&TOKENIZER.tokenize(&text.lossy()))
}

impl PartialEq for Mutes {
    fn eq(&self, other: &Self) -> bool {
        self.from_anyone.phrases() == other.from_anyone.phrases()
            && self.excluding_followed.phrases() == other.excluding_followed.phrases()
    }
}

impl Eq for Mutes {}

impl ViewerProfile {
    pub fn is_underage(&self) -> bool {
        matches!(self.viewer_age, ViewerAge::Known(age) if age < ADULT_AGE_YEARS)
    }

    pub fn has_no_stated_age(&self) -> bool {
        self.viewer_age == ViewerAge::NotStated
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, strum::VariantArray)]
pub enum VerifyBlurSupport {
    #[default]
    Unsupported,
    IosNeedsUpdate,
    AndroidNeedsUpdate,
    Supported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum ClientSwitch {
    ModernBlur,
    StaleTweetLimits,
    CommunityViewerRemovedLimits,
    GoreBlurIgnoresSettings,
    FosnrRules,
    FosnrFallbackDrops,
}

impl ClientSwitch {
    pub const fn default_on(self) -> bool {
        match self {
            Self::StaleTweetLimits | Self::FosnrRules => true,
            Self::ModernBlur
            | Self::CommunityViewerRemovedLimits
            | Self::GoreBlurIgnoresSettings
            | Self::FosnrFallbackDrops => false,
        }
    }

    const fn bit(self) -> u32 {
        1 << self as u8
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ClientSwitchSet(u32);

const _: () = assert!(ClientSwitch::VARIANTS.len() <= u32::BITS as usize);

impl ClientSwitchSet {
    pub const NONE: Self = Self(0);

    pub const DEFAULT_ON: Self = {
        let mut set = Self::NONE;
        let mut rest = ClientSwitch::VARIANTS;
        while let [switch, tail @ ..] = rest {
            if switch.default_on() {
                set = set.with(*switch);
            }
            rest = tail;
        }
        set
    };

    #[must_use]
    pub const fn with(self, switch: ClientSwitch) -> Self {
        Self(self.0 | switch.bit())
    }

    #[cfg(test)]
    #[must_use]
    pub const fn without(self, switch: ClientSwitch) -> Self {
        Self(self.0 & !switch.bit())
    }

    pub const fn contains(self, switch: ClientSwitch) -> bool {
        self.0 & switch.bit() != 0
    }
}

impl std::fmt::Debug for ClientSwitchSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set()
            .entries(
                ClientSwitch::VARIANTS
                    .iter()
                    .filter(|&&switch| self.contains(switch)),
            )
            .finish()
    }
}

impl FromIterator<ClientSwitch> for ClientSwitchSet {
    fn from_iter<I: IntoIterator<Item = ClientSwitch>>(switches: I) -> Self {
        switches.into_iter().fold(Self::NONE, Self::with)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClientCapability {
    pub verify_blur_support: Option<VerifyBlurSupport>,
    pub switches_on: ClientSwitchSet,
}

impl ClientCapability {
    pub const DEFAULT: Self = Self {
        verify_blur_support: Some(VerifyBlurSupport::Unsupported),
        switches_on: ClientSwitchSet::DEFAULT_ON,
    };

    pub const fn has(self, switch: ClientSwitch) -> bool {
        self.switches_on.contains(switch)
    }

    #[cfg(test)]
    #[must_use]
    pub const fn with(self, switch: ClientSwitch) -> Self {
        Self {
            switches_on: self.switches_on.with(switch),
            ..self
        }
    }

    #[cfg(test)]
    #[must_use]
    pub const fn without(self, switch: ClientSwitch) -> Self {
        Self {
            switches_on: self.switches_on.without(switch),
            ..self
        }
    }
}

impl Default for ClientCapability {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum RuleSwitch {
    #[cfg(test)]
    TestOn,
    RegulatedGoodsGambling,
}

impl RuleSwitch {
    pub const fn default_on(self) -> bool {
        match self {
            #[cfg(test)]
            Self::TestOn => true,
            Self::RegulatedGoodsGambling => false,
        }
    }

    const fn bit(self) -> u32 {
        1 << self as u8
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RuleSwitchSet(u32);

const _: () = assert!(RuleSwitch::VARIANTS.len() <= u32::BITS as usize);

impl RuleSwitchSet {
    pub(crate) const NONE: Self = Self(0);

    pub(crate) const DEFAULT_ON: Self = {
        let mut set = Self::NONE;
        let mut rest = RuleSwitch::VARIANTS;
        while let [switch, tail @ ..] = rest {
            if switch.default_on() {
                set = set.with(*switch);
            }
            rest = tail;
        }
        set
    };

    #[must_use]
    pub(crate) const fn with(self, switch: RuleSwitch) -> Self {
        Self(self.0 | switch.bit())
    }

    #[must_use]
    pub(crate) const fn without(self, switch: RuleSwitch) -> Self {
        Self(self.0 & !switch.bit())
    }

    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) const fn contains(self, switch: RuleSwitch) -> bool {
        self.0 & switch.bit() != 0
    }

    pub(crate) const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = RuleSwitch> {
        RuleSwitch::VARIANTS
            .iter()
            .copied()
            .filter(move |&switch| self.contains(switch))
    }
}

#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    strum::EnumString,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum Client {
    #[default]
    Web,
    IosCurrent,
    IosOutdated,
    AndroidCurrent,
    AndroidOutdated,
    AndroidWithoutFosnr,
    MacApp,
}

impl Client {
    const fn app(self) -> (i64, Option<&'static str>) {
        match self {
            Self::Web => (3_033_300, None),
            Self::IosCurrent => (
                129_032,
                Some("Twitter-iPhone/11.11.5 iOS/17.0 (Apple;iPhone15,2;;;;;1;2022)"),
            ),
            Self::IosOutdated => (
                129_032,
                Some("Twitter-iPhone/11.11.4 iOS/17.0 (Apple;iPhone15,2;;;;;1;2022)"),
            ),
            Self::AndroidCurrent => (
                258_901,
                Some(
                    "TwitterAndroid/11.11.0-release.00 (311110000-r-0) Pixel 7/14 \
                     (Google;panther;google;panther;0;;1;2022)",
                ),
            ),
            Self::AndroidOutdated => (
                258_901,
                Some(
                    "TwitterAndroid/11.10.9-release.00 (311109000-r-0) Pixel 7/14 \
                     (Google;panther;google;panther;0;;1;2022)",
                ),
            ),
            Self::AndroidWithoutFosnr => (
                258_901,
                Some(
                    "TwitterAndroid/9.82.0-release.00 (29820000-r-0) Pixel 7/14 \
                     (Google;panther;google;panther;0;;1;2022)",
                ),
            ),
            Self::MacApp => (
                557_701,
                Some("Twitter-Mac/11.11.5 macOS/14.0 (Apple;Mac14,2)"),
            ),
        }
    }

    pub(crate) fn context(
        self,
        viewer_id: Option<u64>,
        country_code: Option<&str>,
    ) -> TwitterContextViewer {
        let (client_application_id, user_agent) = self.app();
        TwitterContextViewer {
            user_id: viewer_id.map_or(0, u64::cast_signed),
            client_application_id,
            user_agent: user_agent.unwrap_or_default().to_string(),
            request_country_code: country_code.unwrap_or_default().to_string(),
            ..Default::default()
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ViewerFeatures {
    pub viewer: Viewer,
    pub(crate) facts: RequestFacts,
}
