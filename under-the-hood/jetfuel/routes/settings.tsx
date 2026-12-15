import { jsx, Icon, Link, Nav, Text, View, l, type Localized } from "@jetfuel";
import { type Context, page, ResponseCode, t } from "@serving";
import { pillSurface, textPrimary, textSecondary } from "../../../ui/themes";
import {
	TRACE_LIMIT_SWITCH,
	TRACE_MIN_AGE_SWITCH,
	TRACE_SETTINGS_ROUTE,
	TRACE_SETTINGS_SWITCH,
	traceTitle,
} from "../../logged_out/cards/under_the_hood/traceView";
import { canMock, loadReport, type Mock, type ReportState } from "./_lib/load";
import { oldEnough, readEnabled, readUsage, resumeDate, type TraceUsage } from "./_lib/trace";
import { Body, HUB_SWITCH, LANDING_PATH, OPEN_SOURCE_URL, Screen, warningText } from "./_lib/ui";

const T = t.Object({
	mock: t.Optional(
		t.Union([t.Literal("none"), t.Literal("pilot"), t.Literal("ineligible"), t.Literal("empty"), t.Literal("labels"), t.Literal("launch")]),
	),
});

const copy = {
	title: l(
		"Under the hood",
		"Title of the Under the hood settings page, which links to X's open-source algorithm, the Under the hood report and the For You timeline trace settings.",
	),
	description: l(
		"See how the X algorithm works and whether your posts' visibility is limited.",
		"Description under the title of the Under the hood settings page.",
	),
	openSource: l("Open-source algorithm", "Row on the Under the hood settings page that opens X's open-source algorithm repository."),
	openSourceDescription: l(
		"Read the X algorithm code that generates the For You feed, including systems that impact post visibility.",
		"Description of the open-source algorithm row on the Under the hood settings page.",
	),
	report: l(
		"Visibility report",
		"Row on the Under the hood settings page that opens the report of labels that may have limited the reach of the user's posts.",
	),
	reportDescription: l(
		"See labels that may have limited the reach of your posts last month.",
		"Description of the visibility report row on the Under the hood settings page.",
	),
	reportReady: (period: string) =>
		l(
			"{period} report ready",
			"Status on the visibility report row of the Under the hood settings page when the user's report is ready; {period} is a month and year, e.g. October 2026.",
			{ period },
		),
	reportReadyNoPeriod: l(
		"Report ready",
		"Status on the visibility report row of the Under the hood settings page when the user's report is ready.",
	),
	requirementsNotMet: l(
		"Requirements not met",
		"Status on a row of the Under the hood settings page when the user doesn't meet the requirements for that feature, e.g. the report or the timeline trace.",
	),
	reportUnavailable: l(
		"Not available yet",
		"Status on the visibility report row of the Under the hood settings page when the user's report doesn't exist yet.",
	),
	traceDescription: l(
		"See each step that builds your For You timeline.",
		"Description of the For You timeline trace row on the Under the hood settings page.",
	),
	tracePaused: (date: string) =>
		l(
			"Paused until {date} · Weekly limit reached",
			"Status on the For You timeline trace row of the Under the hood settings page when the viewer reached the weekly limit; {date} is a day and month, e.g. December 19.",
			{ date },
		),
};

type Status = { t: Localized; mod: string };

const reportStatus = (state: ReportState): Status | undefined => {
	if (state.status === "pilot") return undefined;
	if (state.status === "unavailable") return { t: copy.reportUnavailable, mod: textSecondary };
	if (state.report) {
		return { t: state.info.reportPeriod ? copy.reportReady(state.info.reportPeriod) : copy.reportReadyNoPeriod, mod: "text-green-500" };
	}
	const unmet = state.info.eligibilityChecks.some((check) => !check.value);
	return { t: unmet ? copy.requirementsNotMet : copy.reportUnavailable, mod: textSecondary };
};

const traceStatus = (ctx: Context, eligible: boolean, enabled: boolean | undefined, usage: TraceUsage | undefined): Status | undefined => {
	if (!eligible) return { t: copy.requirementsNotMet, mod: textSecondary };
	if (enabled && usage && usage.remaining <= 0) return { t: copy.tracePaused(resumeDate(ctx, usage.reset_at)), mod: warningText };
	return undefined;
};

const Row = ({
	icon,
	title,
	description,
	status,
	trailing,
}: {
	icon: "code" | "eye" | "bar_chart";
	title: Localized;
	description: Localized;
	status?: Status;
	trailing: "arrow_up_right" | "chevron_right";
}) => (
	<View mod="flex-row w-full items-start gap-4 py-3">
		<Icon key={icon} size={22} mod={`${textSecondary} mt-0.5`} />
		<View mod="flex-col flex-1 gap-0.5">
			<Text t={title} mod={`${textPrimary} text-base`} />
			<Text t={description} mod={`${textSecondary} text-sm leading-snug`} />
			{status ? <Text t={status.t} mod={`${status.mod} text-sm`} /> : null}
		</View>
		<Icon key={trailing} size={18} mod={`${textSecondary} self-center`} />
	</View>
);

export default page("logged_in.under_the_hood.settings", T, async (ctx) => {
	const fs = await ctx.switches();
	if (!fs.isTrue(HUB_SWITCH)) return ResponseCode.notFound;

	const mock: Mock | undefined = canMock(ctx) ? ctx.mock : undefined;
	const traceOn = fs.isTrue(TRACE_SETTINGS_SWITCH);
	const eligible = oldEnough(ctx.user?.id, fs.getInt(TRACE_MIN_AGE_SWITCH));
	const limited = traceOn && eligible && fs.isTrue(TRACE_LIMIT_SWITCH);
	const [state, enabled, usage] = await Promise.all([
		fs.isTrue("rweb_under_the_hood_report_enabled") ? loadReport(ctx, mock) : Promise.resolve<ReportState>({ status: "pilot" }),
		limited ? readEnabled(ctx) : Promise.resolve(undefined),
		limited ? readUsage(ctx) : Promise.resolve(undefined),
	]);

	return (
		<Screen page="under_the_hood_settings">
			<View mod={`${pillSurface} w-12 h-12 rounded-xl items-center justify-center`}>
				<Icon key="code" size={24} mod={textPrimary} />
			</View>
			<Text t={copy.title} mod={`${textPrimary} text-2xl font-bold`} />
			<Body t={copy.description} />
			<View mod="flex-col w-full">
				<Link url={OPEN_SOURCE_URL} scribe:press={{ element: "open_source_algorithm" }} mod="w-full hover:opacity-80">
					<Row icon="code" title={copy.openSource} description={copy.openSourceDescription} trailing="arrow_up_right" />
				</Link>
				<Nav
					to={mock ? `${LANDING_PATH}?mock=${mock}` : LANDING_PATH}
					scribe:press={{ element: "visibility_report" }}
					mod="w-full hover:opacity-80"
				>
					<Row icon="eye" title={copy.report} description={copy.reportDescription} status={reportStatus(state)} trailing="chevron_right" />
				</Nav>
				{traceOn ? (
					<Nav to={TRACE_SETTINGS_ROUTE} scribe:press={{ element: "timeline_trace" }} mod="w-full hover:opacity-80">
						<Row
							icon="bar_chart"
							title={traceTitle()}
							description={copy.traceDescription}
							status={traceStatus(ctx, eligible, enabled, usage)}
							trailing="chevron_right"
						/>
					</Nav>
				) : null}
			</View>
		</Screen>
	);
});
