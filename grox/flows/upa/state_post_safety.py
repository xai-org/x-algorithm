from dataclasses import dataclass
from typing import Annotated

from pydantic import (
    BaseModel,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
)

from grox.flows.upa.models import TweetBoolMetadata


class SentimentAnalysis(BaseModel):
    doom_score: int | None = None
    neutral_score: int | None = None
    uplifting_score: int | None = None
    outrage_score: int | None = None
    is_negative_sentiment: bool | None = None


def _sentiment_or_none(
    value: object, handler: ValidatorFunctionWrapHandler
) -> SentimentAnalysis | None:
    try:
        return handler(value)
    except ValidationError:
        return None


class PostSafetyScreenResult(BaseModel):
    tweet_bool_metadata: TweetBoolMetadata
    sentiment_analysis: Annotated[
        SentimentAnalysis | None, WrapValidator(_sentiment_or_none)
    ] = None


@dataclass
class PostSafetyState:
    result: PostSafetyScreenResult | None = None
