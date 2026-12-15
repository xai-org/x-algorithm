import { jsx, actions, atom, Button, If, Text, View, l, type Localized } from "@jetfuel";
import { type Context, page, ResponseCode, t } from "@serving";
import { toastAction } from "../../../ui/components/xdsToast";
import { XDSTrayOrSheet } from "../../../ui/components/xdsTray";
import { textPrimary, textSecondary } from "../../../ui/themes";
import {
	TRACE_LIMIT_SWITCH,
	TRACE_MIN_AGE_SWITCH,
	TRACE_SETTINGS_SWITCH,
	traceTitle,
} from "../../logged_out/cards/under_the_hood/traceView";
import { oldEnough, readEnabled, readUsage, resumeDate, type TraceUsage } from "./_lib/trace";
import { Banner, Body, Screen, SwitchIndicator, warningText } from "./_lib/ui";

const T = t.Object({});

const copy = {
	description: l(
		"Shows how your For You feed is built. When you refresh For You, you'll see a trace of code that found candidate posts for you, filtered, and ranked them. Each step in the trace links to its open-source code.",
		"Description on the For You timeline trace page; candidate posts are posts being considered for the feed.",
	),
	toggle: l("Show timeline trace", "Label of the switch that turns the For You timeline trace on or off."),
	turnedOn: l("Timeline trace turned on", "Toast shown after the For You timeline trace is turned on."),
	turnedOff: l("Timeline trace turned off", "Toast shown after the For You timeline trace is turned off."),
	saveFailed: l(
		"Couldn't update the timeline trace. Try again in a moment.",
		"Toast shown when turning the For You timeline trace on or off fails.",
	),
	tooNew: l(
		"The timeline trace is available to accounts at least a year old.",
		"Shown instead of the switch on the For You timeline trace page to accounts less than a year old.",
	),
	limit: (limit: string) =>
		l(
			"You can trace up to {limit} timeline loads a week.",
			"Footer on the For You timeline trace page; {limit} is the number of For You loads that can show a trace, e.g. 250.",
			{ limit },
		),
	learnMore: l("Learn more", "Link under the For You timeline trace limit that opens an explanation of the limit."),
	learnMoreTitle: l("About timeline trace limits", "Title of the sheet that explains the For You timeline trace limit."),
	howManyQuestion: l("How many can I trace?", "Question in the sheet that explains the For You timeline trace limit."),
	howManyAnswer: (limit: string) =>
		l(
			"Up to {limit} timeline loads a week. The week starts with your first traced load.",
			"Answer to 'How many can I trace?' in the sheet that explains the For You timeline trace limit; {limit} is a number, e.g. 250.",
			{ limit },
		),
	countsQuestion: l(
		"What counts as one?",
		"Question in the sheet that explains the For You timeline trace limit; 'one' is one traced timeline load.",
	),
	countsAnswer: l(
		"Each time For You loads posts while the trace is on, including when you scroll for more. Your Following timeline doesn't count.",
		"Answer to 'What counts as one?' in the sheet that explains the For You timeline trace limit.",
	),
	atLimitQuestion: l("What happens at the limit?", "Question in the sheet that explains the For You timeline trace limit."),
	atLimitAnswer: l(
		"Your trace pauses, and your timeline works as usual. It comes back a week after your first traced load, without you doing anything.",
		"Answer to 'What happens at the limit?' in the sheet that explains the For You timeline trace limit.",
	),
	pausedBody: (limit: string, date: string) =>
		l(
			"You've traced {limit} timeline loads this week, the weekly limit. The trace comes back on {date}.",
			"Banner on the For You timeline trace page when the viewer reached the limit; {limit} is a number, e.g. 250, and {date} is a day and month, e.g. December 19.",
			{ limit, date },
		),
	pausedUntil: (date: string) =>
		l(
			"Paused until {date}",
			"Shown under the For You timeline trace switch when the viewer reached the limit; {date} is a day and month, e.g. December 19.",
			{ date },
		),
	used: (used: string, limit: string) =>
		l(
			"{used} of {limit} used",
			"Shown under the For You timeline trace switch; {used} is how many traced For You loads count toward the weekly limit of {limit}, e.g. 0 of 250 used.",
			{ used, limit },
		),
	usedResets: (used: string, limit: string, date: string) =>
		l(
			"{used} of {limit} used · Resets {date}",
			"Shown under the For You timeline trace switch; {used} is how many traced For You loads count toward the weekly limit of {limit}, and {date} is the day and month the count resets, e.g. 38 of 250 used · Resets December 1.",
			{ used, limit, date },
		),
};

const usedStatus = (ctx: Context, usage: TraceUsage) => {
	const { format } = new Intl.NumberFormat(ctx.intl.locale);
	const used = format(usage.limit - usage.remaining);
	return usage.remaining < usage.limit
		? copy.usedResets(used, format(usage.limit), resumeDate(ctx, usage.reset_at))
		: copy.used(used, format(usage.limit));
};

const question = (q: Localized, a: Localized) => (
	<View mod="flex-col w-full gap-1">
		<Text t={q} mod={`${textPrimary} text-base font-bold`} />
		<Text t={a} mod={`${textSecondary} text-sm leading-snug`} />
	</View>
);

const limitFooter = (ctx: Context, limit: string) => (
	<View mod="flex-col w-full gap-1">
		<Text t={copy.limit(limit)} mod={`${textSecondary} text-sm leading-snug`} />
		<XDSTrayOrSheet
			ctx={ctx}
			title={copy.learnMoreTitle}
			content={
				<View mod="flex-col w-full gap-4 pb-2">
					{question(copy.howManyQuestion, copy.howManyAnswer(limit))}
					{question(copy.countsQuestion, copy.countsAnswer)}
					{question(copy.atLimitQuestion, copy.atLimitAnswer)}
				</View>
			}
		>
			<Text t={copy.learnMore} mod="text-blue-500 text-sm" />
		</XDSTrayOrSheet>
	</View>
);

export default page("logged_in.under_the_hood.timeline_trace", T, async (ctx) => {
	const fs = await ctx.switches();
	if (!fs.isTrue(TRACE_SETTINGS_SWITCH)) return ResponseCode.notFound;

	if (!oldEnough(ctx.user?.id, fs.getInt(TRACE_MIN_AGE_SWITCH))) {
		return (
			<Screen title={traceTitle()} page="under_the_hood_timeline_trace">
				<Body t={copy.description} />
				<Body t={copy.tooNew} />
			</Screen>
		);
	}

	const [enabled, usage] = await Promise.all([
		readEnabled(ctx),
		fs.isTrue(TRACE_LIMIT_SWITCH) ? readUsage(ctx) : Promise.resolve(undefined),
	]);
	if (enabled === undefined) return ResponseCode.error;
	const limit = usage ? new Intl.NumberFormat(ctx.intl.locale).format(usage.limit) : undefined;
	const resumes = usage && usage.remaining <= 0 ? resumeDate(ctx, usage.reset_at) : undefined;
	const status = resumes ? copy.pausedUntil(resumes) : usage ? usedStatus(ctx, usage) : undefined;

	const on = atom.bool({ value: enabled, id: "under_the_hood_trace_on" });
	const save = (value: boolean) =>
		actions.post_request({
			url: "/under_the_hood/actions/set_home_enabled",
			body: { enabled: String(value) },
			optimistic: on.set(value),
			complete: toastAction(value ? copy.turnedOn : copy.turnedOff, "success", 2),
			error: actions.multi([on.set(!value), toastAction(copy.saveFailed, "error", 2)]),
		});
	const row = (value: boolean) => (
		<Button haptic="light" pressEffect="light" on:press={save(!value)} scribe:press={{ element: "toggle_timeline_trace" }} mod="w-full">
			<View mod="flex-row w-full items-center gap-4 py-3">
				<View mod="flex-col flex-1 gap-0.5">
					<Text t={copy.toggle} mod={`${textPrimary} text-base`} />
					{status ? <Text t={status} mod={`${resumes ? warningText : textSecondary} text-sm`} /> : null}
				</View>
				<SwitchIndicator on={value} dim={resumes !== undefined} />
			</View>
		</Button>
	);

	return (
		<Screen title={traceTitle()} page="under_the_hood_timeline_trace">
			<Body t={copy.description} />
			{resumes && limit ? <Banner title={copy.pausedUntil(resumes)} body={copy.pausedBody(limit, resumes)} /> : null}
			<If cond={on.is(true)} else={row(false)}>
				{row(true)}
			</If>
			{limit ? limitFooter(ctx, limit) : null}
		</Screen>
	);
});
