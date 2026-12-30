"""The web service. python -m marketing_mix serve, then http://127.0.0.1:8000/docs"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import settings as s
from .service import Desk

WARNING = "From supermarkets in Chicago, 1989 to 1997. The price effect comes from one experiment. Test it in your own shops before you believe it."
app = FastAPI(title="What a price and a promotion do", version="1.0.0", description=WARNING)


@lru_cache
def desk() -> Desk:
    return Desk()


class PriceQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str = Field(examples=["tna"])
    change: float = Field(ge=-0.10, le=0.10, description="0.05 is five percent dearer. The experiment went about as far as this, so nothing beyond it is answered")


class PromotionQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str = Field(examples=["cso"])
    strength: float = Field(ge=0, le=1.5, description="1 is a strong promotion week of this category")
    maker_pays: float = Field(0.0, ge=0, le=1, description="the part of the discount that the maker of the goods pays back")


def known(category: str) -> str:
    if category not in desk().categories:
        raise HTTPException(404, f"no model for {category!r}. Known: {', '.join(desk().categories)}")
    return category


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "categories": len(desk().categories), "draws": len(desk().m["price"])}


@app.get("/categories")
def categories() -> list[dict]:
    return [{"category": c, "name": s.CATEGORIES[c], "margin_share": round(float(desk().m["margin_share"][i]), 3)} for i, c in enumerate(desk().categories)]


@app.post("/price")
def price(q: PriceQuestion) -> dict:
    if desk().m["margin_share"][desk().categories.index(known(q.category))] <= 0.05:
        raise HTTPException(422, "this category was sold at a loss, so a percentage of its margin means nothing")
    return desk().price(q.category, q.change) | {"advice": "Run it as a test first, for at least 16 weeks", "from": WARNING}


@app.post("/promotion")
def promotion(q: PromotionQuestion) -> dict:
    return desk().promotion(known(q.category), q.strength, q.maker_pays) | {"kind": "an association, since the shop chose its promotion weeks itself", "from": WARNING}
