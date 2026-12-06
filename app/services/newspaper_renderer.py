from __future__ import annotations

import asyncio
import io
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

logger = logging.getLogger(__name__)

_FONTS_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"

_WIDTH = 1080
_PAD = 44
_INNER_W = _WIDTH - _PAD * 2

_BG_PAPER = (246, 243, 236)
_CARD_BG = (255, 255, 255)
_CARD_ALT = (239, 246, 255)
_CARD_PLANS = (248, 250, 252)
_BORDER = (224, 219, 210)
_INK = (17, 24, 39)
_BODY = (51, 65, 85)
_MUTED = (100, 116, 139)

_WEEKDAYS_UPPER_RU = (
    "ПОНЕДЕЛЬНИК",
    "ВТОРНИК",
    "СРЕДА",
    "ЧЕТВЕРГ",
    "ПЯТНИЦА",
    "СУББОТА",
    "ВОСКРЕСЕНЬЕ",
)

_MONTHS_GEN_RU = (
    "",
    "ЯНВАРЯ",
    "ФЕВРАЛЯ",
    "МАРТА",
    "АПРЕЛЯ",
    "МАЯ",
    "ИЮНЯ",
    "ИЮЛЯ",
    "АВГУСТА",
    "СЕНТЯБРЯ",
    "ОКТЯБРЯ",
    "НОЯБРЯ",
    "ДЕКАБРЯ",
)

_NON_FONT_EMOJI_RE = re.compile(
    "[\U0001f1e0-\U0001faff\u2600-\u27bf\ufe0e\ufe0f\u200d]+",
    flags=re.UNICODE,
)


def _clean_text(text: str) -> str:
    cleaned = _NON_FONT_EMOJI_RE.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _with_unit(raw: str, unit: str) -> str:
    cleaned = _clean_text(raw)
    if not cleaned:
        return ""
    if cleaned.lower().endswith(unit.lower()):
        return cleaned
    return f"{cleaned}{unit}"


@dataclass(slots=True)
class WeatherSummaryData:
    city: str
    temp_c: str
    feels_like_c: str
    condition: str
    wind_ms: str
    day_range_c: str = ""
    precip_pct: str = ""


@dataclass(slots=True)
class NewsCardItem:
    title: str
    date: str
    summary: str
    source: str
    image_bytes: bytes | None = None


@dataclass(slots=True)
class NewspaperIssueData:
    now: datetime
    city_name: str
    weather: WeatherSummaryData | None = None
    reminders: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    world: list[NewsCardItem] = field(default_factory=list)
    russia: list[NewsCardItem] = field(default_factory=list)
    city: list[NewsCardItem] = field(default_factory=list)


@dataclass(slots=True)
class _Fonts:
    masthead: ImageFont.FreeTypeFont
    section_head: ImageFont.FreeTypeFont
    lead_title: ImageFont.FreeTypeFont
    card_title: ImageFont.FreeTypeFont
    body: ImageFont.FreeTypeFont
    body_small: ImageFont.FreeTypeFont
    badge_bold: ImageFont.FreeTypeFont
    meta: ImageFont.FreeTypeFont
    temp_big: ImageFont.FreeTypeFont


def _load_ttf(
    names: tuple[str, ...],
    size: int,
) -> ImageFont.FreeTypeFont:
    for name in names:
        candidate = _FONTS_DIR / name
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    for sys_candidate in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(sys_candidate).is_file():
            return ImageFont.truetype(sys_candidate, size)
    return ImageFont.load_default(size=size)  # type: ignore[return-value]


def _load_fonts() -> _Fonts:
    bold = ("GolosText-Bold.ttf",)
    semi = ("GolosText-SemiBold.ttf", "GolosText-Bold.ttf")
    reg = ("GolosText-Regular.ttf",)
    serif = ("PTSerif-Bold.ttf", "GolosText-Bold.ttf")
    return _Fonts(
        masthead=_load_ttf(serif, 46),
        section_head=_load_ttf(serif, 34),
        lead_title=_load_ttf(bold, 28),
        card_title=_load_ttf(bold, 24),
        body=_load_ttf(reg, 21),
        body_small=_load_ttf(reg, 19),
        badge_bold=_load_ttf(bold, 16),
        meta=_load_ttf(semi, 16),
        temp_big=_load_ttf(bold, 38),
    )


def _text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
) -> int:
    if not text:
        return 0
    box = draw.textbbox((0, 0), text, font=font)
    return int(box[2] - box[0])


def _line_height(font: ImageFont.FreeTypeFont, extra: int = 7) -> int:
    box = font.getbbox("АБвгдеёжЗИйКЛМНопРСТУФХЦЧШЩЪЫЬЭЮЯ0123456789")
    return int(box[3] - box[1]) + extra


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    *,
    max_lines: int | None = None,
) -> list[str]:
    clean = _clean_text(text)
    if not clean:
        return []

    words = clean.split()
    lines: list[str] = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
            continue

        if current:
            lines.append(current)
            if max_lines is not None and len(lines) >= max_lines:
                last = lines[-1]
                while last and _text_width(draw, f"{last}…", font) > max_width:
                    last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
                lines[-1] = f"{last.rstrip(' ,.;:-')}…"
                return lines

        if _text_width(draw, word, font) <= max_width:
            current = word
        else:
            chunk = ""
            for ch in word:
                if _text_width(draw, chunk + ch, font) <= max_width:
                    chunk += ch
                else:
                    if chunk:
                        lines.append(chunk)
                    chunk = ch
            current = chunk

    if current and (max_lines is None or len(lines) < max_lines):
        lines.append(current)
    return lines


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    lines: list[str],
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    *,
    line_gap: int = 7,
) -> int:
    x, y = xy
    step = _line_height(font, extra=line_gap)
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += step
    return y


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    *,
    border: tuple[int, int, int] | None = None,
    pad_x: int = 12,
    pad_y: int = 6,
) -> tuple[int, int]:
    x, y = xy
    tw = _text_width(draw, text, font)
    tb = font.getbbox("АБ09")
    th = int(tb[3] - tb[1])
    w = tw + pad_x * 2
    h = th + pad_y * 2 + 2
    draw.rounded_rectangle(
        (x, y, x + w, y + h),
        radius=h // 2,
        fill=bg,
        outline=border,
        width=1 if border else 0,
    )
    text_y = y + (h - (tb[3] - tb[1])) // 2 - tb[1]
    draw.text((x + pad_x, text_y), text, font=font, fill=fg)
    return w, h


def _format_date_pill(
    raw_date: str,
    now: datetime,
) -> tuple[
    str, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int] | None
]:
    clean_date = _clean_text(raw_date)
    today_str = now.strftime("%d.%m")
    yesterday_str = (now - timedelta(days=1)).strftime("%d.%m")

    if clean_date == today_str:
        return f"СЕГОДНЯ · {clean_date}", (29, 78, 216), (255, 255, 255), None
    if clean_date == yesterday_str:
        return f"ВЧЕРА · {clean_date}", (254, 243, 199), (146, 64, 14), (245, 158, 11)
    if clean_date:
        return clean_date, (226, 232, 240), (30, 41, 59), (203, 213, 225)
    return f"ВЫПУСК {today_str}", (226, 232, 240), (30, 41, 59), (203, 213, 225)


def _decode_rounded_photo(
    raw_bytes: bytes | None,
    target_size: tuple[int, int],
    radius: int,
) -> Image.Image | None:
    if not raw_bytes:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            transposed = ImageOps.exif_transpose(opened)
            rgb = (transposed if transposed is not None else opened).convert("RGB")
            fitted = ImageOps.fit(
                rgb,
                target_size,
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.35),
            )
    except Exception:
        return None

    mask = Image.new("L", target_size, 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle(
        (0, 0, target_size[0] - 1, target_size[1] - 1),
        radius=radius,
        fill=255,
    )
    rgba = fitted.convert("RGBA")
    rgba.putalpha(mask)
    return rgba


class NewspaperRenderer:
    """Renders modern multi-page digital newspaper cards via Pillow."""

    async def render_issue(
        self,
        issue: NewspaperIssueData,
    ) -> list[tuple[str, bytes]]:
        return await asyncio.to_thread(self.render_issue_sync, issue)

    def render_issue_sync(
        self,
        issue: NewspaperIssueData,
    ) -> list[tuple[str, bytes]]:
        fonts = _load_fonts()
        pages: list[tuple[str, bytes]] = []

        specs: list[
            tuple[str, str, str, list[NewsCardItem], tuple[int, int, int], bool]
        ] = [
            (
                "kortex_1_world.png",
                "В МИРЕ",
                "ГЛАВНЫЕ СОБЫТИЯ",
                issue.world,
                (29, 78, 216),
                True,
            ),
            (
                "kortex_2_russia.png",
                "РОССИЯ",
                "ФЕДЕРАЛЬНАЯ ПОВЕСТКА",
                issue.russia,
                (220, 38, 38),
                False,
            ),
            (
                "kortex_3_city.png",
                _clean_text(issue.city_name).upper() or "ГОРОД",
                "МЕСТНАЯ ПОВЕСТКА",
                issue.city,
                (5, 150, 105),
                False,
            ),
        ]

        active_specs = [s for s in specs if s[3]]
        total_pages = len(active_specs)
        for idx, (filename, title, subtitle, items, accent, include_cover) in enumerate(
            active_specs, start=1
        ):
            img_bytes = self._render_single_page(
                issue=issue,
                fonts=fonts,
                section_title=title,
                section_subtitle=subtitle,
                items=items,
                accent=accent,
                include_cover_bento=include_cover,
                page_num=idx,
                total_pages=total_pages,
            )
            pages.append((filename, img_bytes))

        return pages

    def _render_single_page(
        self,
        *,
        issue: NewspaperIssueData,
        fonts: _Fonts,
        section_title: str,
        section_subtitle: str,
        items: list[NewsCardItem],
        accent: tuple[int, int, int],
        include_cover_bento: bool,
        page_num: int,
        total_pages: int,
    ) -> bytes:
        visible_items = items[:4]
        lead_img_w = _INNER_W - 48
        decoded_photos: list[Image.Image | None] = [
            _decode_rounded_photo(
                item.image_bytes,
                (lead_img_w, 280) if idx == 1 else (200, 152),
                radius=14 if idx == 1 else 12,
            )
            for idx, item in enumerate(visible_items, start=1)
        ]

        # First pass on dummy canvas computes exact dynamic page height,
        # second pass paints cleanly onto the final-sized canvas.
        dummy = Image.new("RGB", (_WIDTH, 4000), _BG_PAPER)
        total_height = self._paint_page(
            canvas=dummy,
            issue=issue,
            fonts=fonts,
            section_title=section_title,
            section_subtitle=section_subtitle,
            items=visible_items,
            decoded_photos=decoded_photos,
            accent=accent,
            include_cover_bento=include_cover_bento,
            page_num=page_num,
            total_pages=total_pages,
            paint_images=False,
        )
        canvas = Image.new("RGB", (_WIDTH, total_height), _BG_PAPER)
        self._paint_page(
            canvas=canvas,
            issue=issue,
            fonts=fonts,
            section_title=section_title,
            section_subtitle=section_subtitle,
            items=visible_items,
            decoded_photos=decoded_photos,
            accent=accent,
            include_cover_bento=include_cover_bento,
            page_num=page_num,
            total_pages=total_pages,
            paint_images=True,
        )

        buf = io.BytesIO()
        canvas.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def _paint_page(
        self,
        *,
        canvas: Image.Image,
        issue: NewspaperIssueData,
        fonts: _Fonts,
        section_title: str,
        section_subtitle: str,
        items: list[NewsCardItem],
        decoded_photos: list[Image.Image | None],
        accent: tuple[int, int, int],
        include_cover_bento: bool,
        page_num: int,
        total_pages: int,
        paint_images: bool,
    ) -> int:
        draw = ImageDraw.Draw(canvas)
        y = 34
        now = issue.now
        date_upper = (
            f"{_WEEKDAYS_UPPER_RU[now.weekday()]} · "
            f"{now.day:02d} {_MONTHS_GEN_RU[now.month]} {now.year}"
        )

        if include_cover_bento:
            draw.line((_PAD, y, _WIDTH - _PAD, y), fill=_INK, width=3)
            y += 14
            draw.text((_PAD, y), "KORTEX DAILY", font=fonts.masthead, fill=_INK)
            pw, _ = _draw_pill(
                draw,
                (
                    _WIDTH
                    - _PAD
                    - _text_width(draw, date_upper, fonts.badge_bold)
                    - 24,
                    y + 8,
                ),
                date_upper,
                fonts.badge_bold,
                _INK,
                (255, 255, 255),
            )
            _ = pw
            y += _line_height(fonts.masthead, extra=12)
            draw.line((_PAD, y, _WIDTH - _PAD, y), fill=_INK, width=2)
            draw.line((_PAD, y + 5, _WIDTH - _PAD, y + 5), fill=_BORDER, width=1)
            y += 24
            y = self._paint_cover_bento(draw, issue, fonts, y)
            y += 22
        else:
            draw.text((_PAD, y), "KORTEX DAILY", font=fonts.badge_bold, fill=_INK)
            dw = _text_width(draw, date_upper, fonts.meta)
            draw.text((_WIDTH - _PAD - dw, y), date_upper, font=fonts.meta, fill=_MUTED)
            y += 28
            draw.line((_PAD, y, _WIDTH - _PAD, y), fill=_INK, width=2)
            y += 20

        # Section banner
        draw.rounded_rectangle((_PAD, y + 4, _PAD + 8, y + 42), radius=4, fill=accent)
        draw.text((_PAD + 22, y), section_title, font=fonts.section_head, fill=_INK)
        sub_w = _text_width(draw, section_subtitle, fonts.badge_bold)
        _draw_pill(
            draw,
            (_WIDTH - _PAD - sub_w - 24, y + 6),
            section_subtitle,
            fonts.badge_bold,
            (238, 242, 246),
            accent,
            border=(215, 222, 232),
        )
        y += _line_height(fonts.section_head, extra=14)

        for idx, item in enumerate(items[:4], start=1):
            is_lead = idx == 1
            y = self._paint_news_card(
                canvas=canvas,
                draw=draw,
                fonts=fonts,
                item=item,
                photo=decoded_photos[idx - 1],
                num=idx,
                y=y,
                now=now,
                accent=accent,
                is_lead=is_lead,
                paint_images=paint_images,
            )
            y += 16

        footer_left = "KORTEX DAILY"
        footer_right = f"СТР. {page_num} / {total_pages}"
        draw.text((_PAD, y + 4), footer_left, font=fonts.meta, fill=_MUTED)
        rw = _text_width(draw, footer_right, fonts.meta)
        draw.text(
            (_WIDTH - _PAD - rw, y + 4), footer_right, font=fonts.meta, fill=_MUTED
        )
        return y + 48

    def _paint_cover_bento(
        self,
        draw: ImageDraw.ImageDraw,
        issue: NewspaperIssueData,
        fonts: _Fonts,
        y: int,
    ) -> int:
        gap = 18
        weather_w = 576
        plans_w = _INNER_W - weather_w - gap
        wx = _PAD
        px = _PAD + weather_w + gap
        inner_pad = 20

        # Weather text prep
        w_lines: list[str] = []
        city_label = _clean_text(issue.city_name).upper() or "ПОГОДА"
        temp_text = "—"
        if issue.weather is not None:
            city_label = _clean_text(issue.weather.city).upper() or city_label
            temp_text = _with_unit(issue.weather.temp_c, "°C") or "—"
            feels_val = _with_unit(issue.weather.feels_like_c, "°C")
            cond_val = _clean_text(issue.weather.condition)
            feels_parts = [f"Ощущается {feels_val}" if feels_val else ""]
            if cond_val:
                feels_parts.append(cond_val)
            feels_line = " · ".join(p for p in feels_parts if p)
            if feels_line:
                w_lines.extend(
                    _wrap_text(
                        draw,
                        feels_line,
                        fonts.body_small,
                        weather_w - inner_pad * 2,
                        max_lines=2,
                    )
                )
            wind_val = _with_unit(issue.weather.wind_ms, " м/с")
            stats_parts = [f"Ветер {wind_val}" if wind_val else ""]
            if issue.weather.day_range_c:
                day_val = _with_unit(issue.weather.day_range_c, "°C")
                stats_parts.append(f"Днём {day_val}")
            if issue.weather.precip_pct:
                precip_val = _with_unit(issue.weather.precip_pct, "%")
                stats_parts.append(f"Осадки {precip_val}")
            stats_line = " · ".join(p for p in stats_parts if p)
            if stats_line:
                w_lines.extend(
                    _wrap_text(
                        draw,
                        stats_line,
                        fonts.body_small,
                        weather_w - inner_pad * 2,
                        max_lines=2,
                    )
                )
        else:
            w_lines.append("Прогноз временно недоступен")

        # Plans text prep
        p_lines: list[str] = []
        plan_entries = [
            *[f"• {r}" for r in issue.reminders],
            *[f"• {t}" for t in issue.tasks],
        ]
        if not plan_entries:
            p_lines = ["Напоминаний на сегодня нет", "Открытых задач нет"]
        else:
            shown = plan_entries[:3]
            for entry in shown:
                wrapped = _wrap_text(
                    draw, entry, fonts.body_small, plans_w - inner_pad * 2, max_lines=2
                )
                p_lines.extend(wrapped)
            extra = len(plan_entries) - len(shown)
            if extra > 0:
                p_lines.append(f"+ ещё {extra} (см. в подписи)")

        weather_h = (
            inner_pad * 2
            + 26
            + _line_height(fonts.temp_big, 8)
            + len(w_lines) * _line_height(fonts.body_small, 5)
        )
        plans_h = inner_pad * 2 + 28 + len(p_lines) * _line_height(fonts.body_small, 5)
        box_h = max(weather_h, plans_h, 156)

        # Draw Weather card
        draw.rounded_rectangle(
            (wx, y, wx + weather_w, y + box_h),
            radius=18,
            fill=_CARD_ALT,
            outline=(191, 219, 254),
            width=1,
        )
        cy = y + inner_pad
        draw.text(
            (wx + inner_pad, cy),
            f"ПОГОДА · {city_label}",
            font=fonts.badge_bold,
            fill=(30, 64, 175),
        )
        cy += 26
        draw.text((wx + inner_pad, cy), temp_text, font=fonts.temp_big, fill=_INK)
        cy += _line_height(fonts.temp_big, 8)
        _draw_wrapped(
            draw, (wx + inner_pad, cy), w_lines, fonts.body_small, _BODY, line_gap=5
        )

        # Draw Plans card
        draw.rounded_rectangle(
            (px, y, px + plans_w, y + box_h),
            radius=18,
            fill=_CARD_PLANS,
            outline=_BORDER,
            width=1,
        )
        py = y + inner_pad
        draw.text(
            (px + inner_pad, py),
            "ПЛАНЫ НА СЕГОДНЯ",
            font=fonts.badge_bold,
            fill=(71, 85, 105),
        )
        py += 30
        _draw_wrapped(
            draw,
            (px + inner_pad, py),
            p_lines,
            fonts.body_small,
            _INK if plan_entries else _MUTED,
            line_gap=5,
        )

        return y + box_h

    def _paint_news_card(
        self,
        *,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        fonts: _Fonts,
        item: NewsCardItem,
        photo: Image.Image | None,
        num: int,
        y: int,
        now: datetime,
        accent: tuple[int, int, int],
        is_lead: bool,
        paint_images: bool,
    ) -> int:
        cpad = 24
        content_w = _INNER_W - cpad * 2
        has_img = photo is not None

        date_text, date_bg, date_fg, date_border = _format_date_pill(item.date, now)
        source_raw = _clean_text(item.source).upper() or "ИСТОЧНИК"
        source_text = (
            f"{source_raw[:21].rstrip()}…" if len(source_raw) > 22 else source_raw
        )
        num_text = f"{num:02d}"

        if is_lead:
            hero_h = 280 if has_img else 0
            title_lines = _wrap_text(
                draw, item.title, fonts.lead_title, content_w, max_lines=3
            )
            body_lines = _wrap_text(
                draw, item.summary, fonts.body, content_w, max_lines=6
            )
            body_h = (
                (hero_h + 18 if hero_h else 0)
                + 38  # meta pills row
                + len(title_lines) * _line_height(fonts.lead_title, 7)
                + (10 if body_lines else 0)
                + len(body_lines) * _line_height(fonts.body, 7)
            )
            card_h = cpad * 2 + body_h
        else:
            thumb_w = 200
            thumb_h = 152
            text_w = content_w - thumb_w - 20 if has_img else content_w
            title_lines = _wrap_text(
                draw, item.title, fonts.card_title, text_w, max_lines=3
            )
            body_lines = _wrap_text(
                draw, item.summary, fonts.body_small, text_w, max_lines=5
            )
            text_block_h = (
                36
                + len(title_lines) * _line_height(fonts.card_title, 6)
                + (8 if body_lines else 0)
                + len(body_lines) * _line_height(fonts.body_small, 6)
            )
            inner_h = max(text_block_h, thumb_h) if has_img else text_block_h
            card_h = cpad * 2 + inner_h

        # Draw card background
        draw.rounded_rectangle(
            (_PAD, y, _WIDTH - _PAD, y + card_h),
            radius=20 if is_lead else 16,
            fill=_CARD_BG,
            outline=_BORDER,
            width=1,
        )

        cx = _PAD + cpad
        cy = y + cpad

        if is_lead and photo is not None:
            if paint_images:
                canvas.paste(photo, (cx, cy), photo)
            cy += 280 + 18

        # Meta pills row: DATE PILL + SOURCE PILL + NUMBER BADGE
        dw_pill, _ = _draw_pill(
            draw,
            (cx, cy),
            date_text,
            fonts.badge_bold,
            date_bg,
            date_fg,
            border=date_border,
        )
        _draw_pill(
            draw,
            (cx + dw_pill + 10, cy),
            source_text,
            fonts.meta,
            (241, 245, 249),
            (71, 85, 105),
        )
        num_area_right = (
            _WIDTH - _PAD - cpad - 220
            if (not is_lead and has_img)
            else _WIDTH - _PAD - cpad
        )
        nw = _text_width(draw, num_text, fonts.badge_bold) + 20
        _draw_pill(
            draw,
            (num_area_right - nw, cy),
            num_text,
            fonts.badge_bold,
            accent,
            (255, 255, 255),
            pad_x=10,
        )
        cy += 38 if is_lead else 36

        if not is_lead and photo is not None and paint_images:
            thumb_x = _WIDTH - _PAD - cpad - 200
            thumb_y = y + cpad
            canvas.paste(photo, (thumb_x, thumb_y), photo)

        t_font = fonts.lead_title if is_lead else fonts.card_title
        b_font = fonts.body if is_lead else fonts.body_small
        t_gap = 7 if is_lead else 6
        b_gap = 7 if is_lead else 6

        cy = _draw_wrapped(draw, (cx, cy), title_lines, t_font, _INK, line_gap=t_gap)
        if body_lines:
            cy += 10 if is_lead else 8
            _draw_wrapped(draw, (cx, cy), body_lines, b_font, _BODY, line_gap=b_gap)

        return y + card_h
