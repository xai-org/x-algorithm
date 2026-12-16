use crate::hydration::{Hydrator, Hydrators};
use crate::models::{
    ClientCapability, EdgeSet, Placement, PostCandidate, PostEntity, Quote, RequestFacts,
    RuleSwitchSet, SearchContext, UserCandidate, UserEntity, Viewer, ViewerFeatures, ViewerProfile,
};
use crate::params::{CountryList, CountryLists, ViewerCountryMatch};
use crate::rules::RequestExperiments;

#[inline]
pub(super) fn viewer_countries(
    viewer: &ViewerFeatures,
    country_lists: &CountryLists,
) -> ViewerCountryMatch {
    let account_country = match &viewer.viewer {
        Viewer::LoggedIn { profile, .. } => profile.account_country_code.as_deref(),
        Viewer::LoggedOut => None,
    };
    country_lists.match_viewer(viewer.facts.request_country(), account_country)
}

#[derive(Clone, Copy)]
pub(crate) struct RuleContext<'a> {
    viewer: &'a ViewerFeatures,
    author: &'a UserEntity,
    edges: EdgeSet,
    quote: Option<Quote>,
    post: Option<&'a PostEntity>,
    failed: Hydrators,
    placement: Placement,
    countries: ViewerCountryMatch,
    #[cfg(test)]
    hydrated: Hydrators,
    #[cfg(test)]
    allowed: Hydrators,
}

impl<'a> RuleContext<'a> {
    #[inline]
    pub(super) fn for_post(
        viewer: &'a ViewerFeatures,
        candidate: &'a PostCandidate,
        placement: Placement,
        countries: ViewerCountryMatch,
    ) -> Self {
        Self {
            viewer,
            author: &candidate.author,
            edges: candidate.edges,
            quote: None,
            post: Some(&candidate.post),
            failed: candidate.failed,
            placement,
            countries,
            #[cfg(test)]
            hydrated: Hydrators::all(),
            #[cfg(test)]
            allowed: Hydrators::all(),
        }
    }

    #[inline]
    pub(super) fn for_post_author(
        viewer: &'a ViewerFeatures,
        candidate: &'a PostCandidate,
        user_reads: Hydrators,
        placement: Placement,
        countries: ViewerCountryMatch,
    ) -> Self {
        Self {
            viewer,
            author: &candidate.author,
            edges: candidate.edges,
            quote: None,
            post: None,
            failed: candidate.failed.intersection(user_reads),
            placement,
            countries,
            #[cfg(test)]
            hydrated: Hydrators::all(),
            #[cfg(test)]
            allowed: Hydrators::all(),
        }
    }

    #[inline]
    pub(super) fn for_user(
        viewer: &'a ViewerFeatures,
        user: &'a UserCandidate,
        placement: Placement,
        countries: ViewerCountryMatch,
    ) -> Self {
        Self {
            viewer,
            author: &user.user,
            edges: user.edges,
            quote: user.quote,
            post: None,
            failed: user.failed,
            placement,
            countries,
            #[cfg(test)]
            hydrated: Hydrators::all(),
            #[cfg(test)]
            allowed: Hydrators::all(),
        }
    }

    #[cfg(test)]
    pub(super) fn hydrated_by(self, hydrated: Hydrators) -> Self {
        Self { hydrated, ..self }
    }

    #[inline]
    pub(super) fn narrow(&self, required: Hydrators) -> Self {
        #[cfg(test)]
        {
            let missing = required.difference(self.hydrated);
            if let Some(hydrator) = missing.iter().next() {
                panic!("a rule reads {hydrator:?}, which its policy does not derive");
            }
        }
        #[cfg(not(test))]
        let _ = required;
        Self {
            #[cfg(test)]
            allowed: required,
            ..*self
        }
    }

    #[inline]
    fn check(&self, required: Hydrators) -> &Self {
        #[cfg(test)]
        {
            let missing = required.difference(self.allowed);
            if let Some(hydrator) = missing.iter().next() {
                panic!("a leaf read {hydrator:?} without declaring it in requirements()");
            }
        }
        #[cfg(not(test))]
        let _ = required;
        self
    }

    #[inline]
    pub(super) fn failed(&self) -> Hydrators {
        self.failed
    }

    #[inline]
    pub(super) fn experiments(&self) -> &'a RequestExperiments {
        self.request_facts().experiments()
    }

    #[inline]
    fn request_facts(&self) -> &'a RequestFacts {
        &self.viewer.facts
    }

    #[inline]
    pub(super) fn viewer_id(&self) -> Option<u64> {
        self.viewer.viewer.user_id()
    }

    #[inline]
    pub(super) fn request_country(&self) -> Option<&'a str> {
        self.request_facts().request_country()
    }

    #[inline]
    pub(super) fn client_capability(&self) -> ClientCapability {
        self.request_facts().client_capability()
    }

    #[inline]
    pub(super) fn rule_switches(&self) -> RuleSwitchSet {
        self.request_facts().rule_switches()
    }

    #[inline]
    pub(super) fn search(&self) -> SearchContext {
        self.request_facts().search()
    }

    #[inline]
    pub(super) fn placement(&self) -> Placement {
        self.placement
    }

    #[inline]
    pub(super) fn request_country_in(&self, list: CountryList) -> bool {
        self.countries.request.contains(list)
    }

    #[inline]
    pub(super) fn account_or_request_country_in(&self, list: CountryList) -> bool {
        self.check(Hydrators::of(Hydrator::ViewerAccount))
            .countries
            .account_or_request
            .contains(list)
    }

    #[inline]
    pub(super) fn author_id(&self) -> u64 {
        self.author.id
    }

    #[inline]
    pub(super) fn quote(&self) -> Option<Quote> {
        self.quote
    }

    #[inline]
    pub(super) fn tweet_id(&self) -> Option<u64> {
        self.post.map(|post| post.tweet_id)
    }

    #[inline]
    pub(super) fn author(&self, node: Hydrator) -> &'a UserEntity {
        self.check(Hydrators::of(node)).author
    }

    #[inline]
    pub(super) fn viewer(&self, node: Hydrator) -> &'a Viewer {
        &self.check(Hydrators::of(node)).viewer.viewer
    }

    #[inline]
    pub(super) fn viewer_profile(&self, node: Hydrator) -> Option<&'a ViewerProfile> {
        match self.viewer(node) {
            Viewer::LoggedIn { profile, .. } => Some(profile),
            Viewer::LoggedOut => None,
        }
    }

    #[inline]
    pub(super) fn post(&self, node: Hydrator) -> Option<&'a PostEntity> {
        self.post_for(Hydrators::of(node))
    }

    #[inline]
    pub(super) fn post_for(&self, nodes: Hydrators) -> Option<&'a PostEntity> {
        self.check(nodes).post
    }

    #[inline]
    pub(super) fn author_raw(&self) -> &'a UserEntity {
        self.author
    }

    #[inline]
    pub(super) fn post_raw(&self) -> Option<&'a PostEntity> {
        self.post
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn viewer_raw(&self) -> &'a ViewerFeatures {
        self.viewer
    }

    #[inline]
    pub(super) fn edges_raw(&self) -> EdgeSet {
        self.edges
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn countries(&self) -> ViewerCountryMatch {
        self.countries
    }

    #[inline]
    pub(super) fn edge(&self, node: Hydrator) -> bool {
        debug_assert!(node.is_viewer_edge(), "{node:?} is not a viewer edge node");
        self.check(Hydrators::of(node)).edges.contains(node)
    }

    #[inline]
    pub(super) fn pair_edge(&self, node: Hydrator) -> bool {
        self.check(Hydrators::of(node))
            .quote
            .is_some_and(|quote| quote.pair_edges.contains(node))
    }
}
