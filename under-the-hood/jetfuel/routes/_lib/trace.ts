import { type Context, isProd } from "@serving";
import { postCreatedAt } from "./report";

export type TraceUsage = { limit: number; remaining: number; reset_at: string };

const MIN_ACCOUNT_AGE_DAYS = 365;
const DAY_MS = 86_400_000;

export const oldEnough = (userId: string | undefined) =>
	!userId || Date.now() - postCreatedAt(userId).getTime() >= MIN_ACCOUNT_AGE_DAYS * DAY_MS;

export async function readEnabled(ctx: Context): Promise<boolean | undefined> {
	try {
		const result = await ctx.bird.$gql.UnderTheHoodHomeEnabled(undefined, { noCache: true });
		return typeof result.under_the_hood_home_enabled === "boolean" ? result.under_the_hood_home_enabled : undefined;
	} catch (e) {
		!isProd && console.error("[under_the_hood] setting fetch failed", e);
		return undefined;
	}
}

export async function readUsage(ctx: Context): Promise<TraceUsage | undefined> {
	try {
		const result = await ctx.bird.$gql.UnderTheHoodTraceUsage(undefined, { noCache: true });
		return result.under_the_hood_trace_usage ?? undefined;
	} catch (e) {
		!isProd && console.error("[under_the_hood] usage fetch failed", e);
		return undefined;
	}
}

export const resumeDate = (ctx: Context, resetAt: string) =>
	new Intl.DateTimeFormat(ctx.intl.locale, { month: "long", day: "numeric", timeZone: ctx.timezone || undefined }).format(
		new Date(Number(resetAt) * 1000),
	);
