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
_MAX_ITEMS_PER_SECTION = 8
_ITEMS_PER_PAGE = 4


def briefing_edition_label(now: datetime) -> tuple[str, str]:
    if 5 <= now.hour < 12:
        return "☀️", "Утренний брифинг"
    if 12 <= now.hour < 17:
        return "🌤", "Дневной брифинг"
    return "🌙", "Вечерний брифинг"


_BG_PAPER = (246, 243, 236)
_CARD_BG = (255, 255, 255)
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


@dataclass(slots=True)
class HourlySlotData:
    time: str
    temp_c: str
    condition: str
    is_precip: bool = False


@dataclass(slots=True)
class OverviewWeatherData:
    city: str
    temp_c: str
    feels_like_c: str
    condition: str
    wind_ms: str
    wind_gusts_ms: str = ""
    humidity_pct: str = ""
    day_range_c: str = ""
    day_condition: str = ""
    precip_summary: str = ""
    has_precip: bool = False
    hourly_slots: list[HourlySlotData] = field(default_factory=list)
    outfit_tag: str = ""
    outfit_advice: str = ""


@dataclass(slots=True)
class OverviewCardData:
    now: datetime
    city_name: str
    weather: OverviewWeatherData | None = None
    reminders: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)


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
    world: list[NewsCardItem] = field(default_factory=list)
    russia: list[NewsCardItem] = field(default_factory=list)
    city: list[NewsCardItem] = field(default_factory=list)


@dataclass(slots=True)
class _Fonts:
    masthead: ImageFont.FreeTypeFont
    section_head: ImageFont.FreeTypeFont
    temp_hero: ImageFont.FreeTypeFont
    lead_title: ImageFont.FreeTypeFont
    card_title: ImageFont.FreeTypeFont
    body: ImageFont.FreeTypeFont
    body_small: ImageFont.FreeTypeFont
    badge_bold: ImageFont.FreeTypeFont
    meta: ImageFont.FreeTypeFont
    hourly_cond: ImageFont.FreeTypeFont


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
        temp_hero=_load_ttf(bold, 58),
        lead_title=_load_ttf(bold, 28),
        card_title=_load_ttf(bold, 24),
        body=_load_ttf(reg, 21),
        body_small=_load_ttf(reg, 19),
        badge_bold=_load_ttf(bold, 16),
        meta=_load_ttf(semi, 16),
        hourly_cond=_load_ttf(reg, 15),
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

    match = re.match(r"^(\d{2}\.\d{2})(?:\s+(\d{2}:\d{2}))?$", clean_date)
    if match:
        date_part = match.group(1)
        time_part = match.group(2)
        if date_part == today_str:
            label = f"СЕГОДНЯ · {time_part}" if time_part else f"СЕГОДНЯ · {date_part}"
            return label, (29, 78, 216), (255, 255, 255), None
        if date_part == yesterday_str:
            label = f"ВЧЕРА · {time_part}" if time_part else f"ВЧЕРА · {date_part}"
            return label, (254, 243, 199), (146, 64, 14), (245, 158, 11)
        label = f"{date_part} · {time_part}" if time_part else date_part
        return label, (226, 232, 240), (30, 41, 59), (203, 213, 225)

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
    """Renders Morning Dashboard and multi-page digital newspaper cards via Pillow."""

    async def render_overview(
        self,
        data: OverviewCardData,
    ) -> tuple[str, bytes]:
        return await asyncio.to_thread(self.render_overview_sync, data)

    def render_overview_sync(
        self,
        data: OverviewCardData,
    ) -> tuple[str, bytes]:
        fonts = _load_fonts()
        dummy = Image.new("RGB", (_WIDTH, 4000), _BG_PAPER)
        total_height = self._paint_overview(
            canvas=dummy,
            data=data,
            fonts=fonts,
        )
        canvas = Image.new("RGB", (_WIDTH, total_height), _BG_PAPER)
        self._paint_overview(
            canvas=canvas,
            data=data,
            fonts=fonts,
        )
        buf = io.BytesIO()
        canvas.save(buf, format="PNG", optimize=True)
        return "kortex_0_briefing.png", buf.getvalue()

    def _paint_cover_masthead(
        self,
        draw: ImageDraw.ImageDraw,
        fonts: _Fonts,
        now: datetime,
    ) -> int:
        y = 34
        date_upper = (
            f"{_WEEKDAYS_UPPER_RU[now.weekday()]} · "
            f"{now.day:02d} {_MONTHS_GEN_RU[now.month]} {now.year}"
        )
        draw.line((_PAD, y, _WIDTH - _PAD, y), fill=_INK, width=3)
        y += 14
        draw.text((_PAD, y), "KORTEX DAILY", font=fonts.masthead, fill=_INK)
        _draw_pill(
            draw,
            (
                _WIDTH - _PAD - _text_width(draw, date_upper, fonts.badge_bold) - 24,
                y + 8,
            ),
            date_upper,
            fonts.badge_bold,
            _INK,
            (255, 255, 255),
        )
        y += _line_height(fonts.masthead, extra=12)
        draw.line((_PAD, y, _WIDTH - _PAD, y), fill=_INK, width=2)
        draw.line((_PAD, y + 5, _WIDTH - _PAD, y + 5), fill=_BORDER, width=1)
        return y + 22

    def _paint_overview(
        self,
        *,
        canvas: Image.Image,
        data: OverviewCardData,
        fonts: _Fonts,
    ) -> int:
        draw = ImageDraw.Draw(canvas)
        y = self._paint_cover_masthead(draw, fonts, data.now)

        # Section banner
        accent = (29, 78, 216)
        draw.rounded_rectangle((_PAD, y + 4, _PAD + 8, y + 42), radius=4, fill=accent)
        draw.text(
            (_PAD + 22, y),
            briefing_edition_label(data.now)[1].upper(),
            font=fonts.section_head,
            fill=_INK,
        )
        sub_label = _clean_text(data.city_name).upper() or "СВОДКА ДНЯ"
        sub_w = _text_width(draw, sub_label, fonts.badge_bold)
        _draw_pill(
            draw,
            (_WIDTH - _PAD - sub_w - 24, y + 6),
            sub_label,
            fonts.badge_bold,
            (238, 242, 246),
            accent,
            border=(215, 222, 232),
        )
        y += _line_height(fonts.section_head, extra=14)

        y = self._paint_overview_weather_card(draw, data, fonts, y)
        y += 16

        if data.weather and _clean_text(data.weather.outfit_advice):
            y = self._paint_outfit_card(draw, data.weather, fonts, y)
            y += 16

        y = self._paint_overview_plans_row(draw, data, fonts, y)
        y += 18

        footer_left = "KORTEX DAILY"
        footer_right = "ПОГОДА · ГАРДЕРОБ · ПЛАНЫ"
        draw.text((_PAD, y + 4), footer_left, font=fonts.meta, fill=_MUTED)
        rw = _text_width(draw, footer_right, fonts.meta)
        draw.text(
            (_WIDTH - _PAD - rw, y + 4), footer_right, font=fonts.meta, fill=_MUTED
        )
        return y + 46

    def _paint_overview_weather_card(
        self,
        draw: ImageDraw.ImageDraw,
        data: OverviewCardData,
        fonts: _Fonts,
        y: int,
    ) -> int:
        cpad = 26
        inner_w = _INNER_W - cpad * 2
        w = data.weather

        if w is None:
            card_h = cpad * 2 + 64
            draw.rounded_rectangle(
                (_PAD, y, _WIDTH - _PAD, y + card_h),
                radius=20,
                fill=(240, 246, 255),
                outline=(191, 219, 254),
                width=1,
            )
            draw.text(
                (_PAD + cpad, y + cpad),
                "ПОГОДА",
                font=fonts.badge_bold,
                fill=(30, 64, 175),
            )
            draw.text(
                (_PAD + cpad, y + cpad + 30),
                "Данные прогноза временно недоступны.",
                font=fonts.body,
                fill=_MUTED,
            )
            return y + card_h

        city_label = _clean_text(w.city or data.city_name).upper() or "ГОРОД"
        cond_pill = _clean_text(w.condition).upper() or "ПРОГНОЗ"
        temp_text = _clean_text(w.temp_c)
        if not temp_text:
            note_lines = _wrap_text(
                draw,
                _clean_text(w.condition) or "Данные прогноза обновлены.",
                fonts.body,
                inner_w,
                max_lines=3,
            )
            card_h = cpad * 2 + 40 + len(note_lines) * _line_height(fonts.body, 7)
            draw.rounded_rectangle(
                (_PAD, y, _WIDTH - _PAD, y + card_h),
                radius=20,
                fill=(240, 246, 255),
                outline=(191, 219, 254),
                width=1,
            )
            draw.text(
                (_PAD + cpad, y + cpad),
                f"ПОГОДА · {city_label}",
                font=fonts.badge_bold,
                fill=(30, 64, 175),
            )
            _draw_wrapped(
                draw,
                (_PAD + cpad, y + cpad + 38),
                note_lines,
                fonts.body,
                _INK,
                line_gap=7,
            )
            return y + card_h

        if not temp_text.endswith("°C"):
            temp_text = f"{temp_text}°C"

        feels_clean = _clean_text(w.feels_like_c)
        if feels_clean and not feels_clean.endswith("°C"):
            feels_clean = f"{feels_clean}°C"
        feels_line = f"Ощущается {feels_clean}" if feels_clean else ""

        right_col_x_offset = 325
        right_col_w = inner_w - right_col_x_offset
        detail_lines: list[str] = []
        if w.day_range_c or w.day_condition:
            day_str = _clean_text(w.day_range_c)
            if day_str and not day_str.endswith("°C"):
                day_str = f"{day_str}°C"
            dcond = _clean_text(w.day_condition)
            d_join = ", ".join(p for p in (day_str, dcond) if p)
            detail_lines.extend(
                _wrap_text(
                    draw, f"Днём: {d_join}", fonts.body, right_col_w, max_lines=2
                )
            )
        wind_clean = _clean_text(w.wind_ms)
        if wind_clean:
            wind_str = f"Ветер: {wind_clean} м/с"
            gust_clean = _clean_text(w.wind_gusts_ms)
            if gust_clean:
                wind_str += f" (порывы до {gust_clean} м/с)"
            detail_lines.extend(
                _wrap_text(draw, wind_str, fonts.body, right_col_w, max_lines=2)
            )
        hum_clean = _clean_text(w.humidity_pct)
        if hum_clean:
            detail_lines.append(f"Влажность: {hum_clean}%")

        left_hero_h = _line_height(fonts.temp_hero, 8) + (
            _line_height(fonts.body_small, 4) if feels_line else 0
        )
        right_hero_h = len(detail_lines) * _line_height(fonts.body, 7)
        hero_row_h = max(left_hero_h, right_hero_h, 88)

        # Precipitation strip geometry
        precip_text = _clean_text(w.precip_summary)
        precip_box_h = 0
        precip_lines: list[str] = []
        precip_badge_w = 0
        if precip_text:
            precip_badge_w = _text_width(draw, "ОСАДКИ", fonts.badge_bold) + 24
            p_text_w = inner_w - 28 - precip_badge_w - 14
            precip_lines = _wrap_text(
                draw, precip_text, fonts.body_small, p_text_w, max_lines=2
            )
            p_lines_h = max(len(precip_lines), 1) * _line_height(fonts.body_small, 5)
            precip_box_h = max(p_lines_h + 22, 48)

        # Hourly slots geometry
        slots = w.hourly_slots[:5]
        slot_box_h = 0
        slot_wraps: list[list[str]] = []
        slot_w = 0
        slot_gap = 12
        if slots:
            slot_w = (inner_w - slot_gap * (len(slots) - 1)) // len(slots)
            max_cond_lines = 1
            for s in slots:
                wrapped = _wrap_text(
                    draw,
                    _clean_text(s.condition),
                    fonts.hourly_cond,
                    slot_w - 20,
                    max_lines=2,
                )
                slot_wraps.append(wrapped)
                max_cond_lines = max(max_cond_lines, len(wrapped))
            slot_box_h = (
                14
                + _line_height(fonts.badge_bold, 6)
                + _line_height(fonts.card_title, 6)
                + max_cond_lines * _line_height(fonts.hourly_cond, 4)
                + 10
            )

        card_h = (
            cpad * 2
            + 38  # top label + pill
            + hero_row_h
            + (18 + precip_box_h if precip_box_h else 0)
            + (18 + slot_box_h if slot_box_h else 0)
        )

        # Paint Weather background
        draw.rounded_rectangle(
            (_PAD, y, _WIDTH - _PAD, y + card_h),
            radius=20,
            fill=(240, 246, 255),
            outline=(191, 219, 254),
            width=1,
        )

        cx = _PAD + cpad
        cy = y + cpad
        draw.text(
            (cx, cy + 4),
            f"ПОГОДА · {city_label}",
            font=fonts.badge_bold,
            fill=(30, 64, 175),
        )
        pill_bg = (29, 78, 216) if w.has_precip else (226, 232, 240)
        pill_fg = (255, 255, 255) if w.has_precip else (30, 41, 59)
        pill_w = _text_width(draw, cond_pill, fonts.badge_bold) + 24
        _draw_pill(
            draw,
            (cx + inner_w - pill_w, cy - 2),
            cond_pill,
            fonts.badge_bold,
            pill_bg,
            pill_fg,
        )
        cy += 40

        # Paint Hero temperature + stacked stats
        draw.text((cx, cy - 4), temp_text, font=fonts.temp_hero, fill=_INK)
        if feels_line:
            draw.text(
                (cx, cy + _line_height(fonts.temp_hero, 2)),
                feels_line,
                font=fonts.body_small,
                fill=(30, 64, 175),
            )
        if detail_lines:
            _draw_wrapped(
                draw,
                (cx + right_col_x_offset, cy + 2),
                detail_lines,
                fonts.body,
                _BODY,
                line_gap=7,
            )
        cy += hero_row_h

        # Paint Precipitation bar
        if precip_box_h:
            cy += 16
            strip_fill = (219, 234, 254) if w.has_precip else (226, 232, 240)
            strip_border = (147, 197, 253) if w.has_precip else (203, 213, 225)
            draw.rounded_rectangle(
                (cx, cy, cx + inner_w, cy + precip_box_h),
                radius=12,
                fill=strip_fill,
                outline=strip_border,
                width=1,
            )
            badge_bg = (29, 78, 216) if w.has_precip else (71, 85, 105)
            _draw_pill(
                draw,
                (cx + 14, cy + 10),
                "ОСАДКИ",
                fonts.badge_bold,
                badge_bg,
                (255, 255, 255),
            )
            _draw_wrapped(
                draw,
                (cx + 14 + precip_badge_w + 14, cy + 12),
                precip_lines,
                fonts.body_small,
                _INK,
                line_gap=5,
            )
            cy += precip_box_h

        # Paint Hourly slots row
        if slots:
            cy += 18
            for idx, slot in enumerate(slots):
                sx = cx + idx * (slot_w + slot_gap)
                is_p = slot.is_precip
                s_fill = (219, 234, 254) if is_p else _CARD_BG
                s_border = (147, 197, 253) if is_p else (203, 213, 225)
                draw.rounded_rectangle(
                    (sx, cy, sx + slot_w, cy + slot_box_h),
                    radius=14,
                    fill=s_fill,
                    outline=s_border,
                    width=1,
                )
                ty = cy + 12
                t_col = (29, 78, 216) if is_p else _MUTED
                draw.text(
                    (sx + 12, ty),
                    _clean_text(slot.time),
                    font=fonts.badge_bold,
                    fill=t_col,
                )
                ty += _line_height(fonts.badge_bold, 6)
                s_temp = _clean_text(slot.temp_c)
                if s_temp and not s_temp.endswith("°C"):
                    s_temp = f"{s_temp}°C"
                draw.text((sx + 12, ty), s_temp, font=fonts.card_title, fill=_INK)
                ty += _line_height(fonts.card_title, 6)
                _draw_wrapped(
                    draw,
                    (sx + 12, ty),
                    slot_wraps[idx],
                    fonts.hourly_cond,
                    _BODY,
                    line_gap=4,
                )

        return y + card_h

    def _paint_outfit_card(
        self,
        draw: ImageDraw.ImageDraw,
        weather: OverviewWeatherData,
        fonts: _Fonts,
        y: int,
    ) -> int:
        cpad = 24
        content_w = _INNER_W - cpad * 2
        advice = _clean_text(weather.outfit_advice)
        lines = _wrap_text(draw, advice, fonts.body, content_w, max_lines=6)
        card_h = cpad * 2 + 38 + len(lines) * _line_height(fonts.body, 7)

        draw.rounded_rectangle(
            (_PAD, y, _WIDTH - _PAD, y + card_h),
            radius=18,
            fill=_CARD_BG,
            outline=_BORDER,
            width=1,
        )
        cx = _PAD + cpad
        cy = y + cpad
        pw, _ = _draw_pill(
            draw,
            (cx, cy),
            "ЧТО НАДЕТЬ",
            fonts.badge_bold,
            (55, 48, 163),
            (255, 255, 255),
        )
        tag = _clean_text(weather.outfit_tag).upper()
        if tag:
            _draw_pill(
                draw,
                (cx + pw + 10, cy),
                tag,
                fonts.badge_bold,
                (238, 242, 255),
                (55, 48, 163),
                border=(199, 210, 254),
            )
        cy += 42
        _draw_wrapped(draw, (cx, cy), lines, fonts.body, _INK, line_gap=7)
        return y + card_h

    def _paint_overview_plans_row(
        self,
        draw: ImageDraw.ImageDraw,
        data: OverviewCardData,
        fonts: _Fonts,
        y: int,
    ) -> int:
        gap = 18
        col_w = (_INNER_W - gap) // 2
        pad = 22
        text_w = col_w - pad * 2

        rem_lines: list[str] = []
        if data.reminders:
            for item in data.reminders:
                rem_lines.extend(
                    _wrap_text(
                        draw,
                        f"• {_clean_text(item)}",
                        fonts.body_small,
                        text_w,
                        max_lines=3,
                    )
                )
        else:
            rem_lines = ["Напоминаний на сегодня нет."]

        task_lines: list[str] = []
        if data.tasks:
            for item in data.tasks:
                task_lines.extend(
                    _wrap_text(
                        draw,
                        f"• {_clean_text(item)}",
                        fonts.body_small,
                        text_w,
                        max_lines=3,
                    )
                )
        else:
            task_lines = ["Открытых задач нет."]

        rem_h = pad * 2 + 40 + len(rem_lines) * _line_height(fonts.body_small, 6)
        task_h = pad * 2 + 40 + len(task_lines) * _line_height(fonts.body_small, 6)
        box_h = max(rem_h, task_h, 132)

        boxes = (
            (
                _PAD,
                "НАПОМИНАНИЯ",
                len(data.reminders),
                (29, 78, 216),
                rem_lines,
                bool(data.reminders),
            ),
            (
                _PAD + col_w + gap,
                "ЗАДАЧИ",
                len(data.tasks),
                (5, 150, 105),
                task_lines,
                bool(data.tasks),
            ),
        )
        for bx, title, count, accent, lines, has_items in boxes:
            draw.rounded_rectangle(
                (bx, y, bx + col_w, y + box_h),
                radius=18,
                fill=_CARD_BG,
                outline=_BORDER,
                width=1,
            )
            by = y + pad
            draw.text((bx + pad, by + 2), title, font=fonts.badge_bold, fill=accent)
            cnt_txt = str(count)
            cw = _text_width(draw, cnt_txt, fonts.badge_bold) + 20
            _draw_pill(
                draw,
                (bx + col_w - pad - cw, by - 2),
                cnt_txt,
                fonts.badge_bold,
                (241, 245, 249),
                accent if has_items else _MUTED,
                pad_x=10,
                pad_y=4,
            )
            by += 40
            _draw_wrapped(
                draw,
                (bx + pad, by),
                lines,
                fonts.body_small,
                _INK if has_items else _MUTED,
                line_gap=6,
            )

        return y + box_h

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

        specs: list[tuple[str, str, str, list[NewsCardItem], tuple[int, int, int]]] = [
            (
                "kortex_1_world",
                "В МИРЕ",
                "ГЛАВНЫЕ СОБЫТИЯ",
                issue.world,
                (29, 78, 216),
            ),
            (
                "kortex_2_russia",
                "РОССИЯ",
                "ФЕДЕРАЛЬНАЯ ПОВЕСТКА",
                issue.russia,
                (220, 38, 38),
            ),
            (
                "kortex_3_city",
                _clean_text(issue.city_name).upper() or "ГОРОД",
                "МЕСТНАЯ ПОВЕСТКА",
                issue.city,
                (5, 150, 105),
            ),
        ]

        page_jobs: list[
            tuple[
                str,
                str,
                str,
                list[NewsCardItem],
                tuple[int, int, int],
                int,
                bool,
            ]
        ] = []
        for base_name, title, subtitle, section_items, accent in specs:
            capped = section_items[:_MAX_ITEMS_PER_SECTION]
            if not capped:
                continue
            for chunk_idx in range(0, len(capped), _ITEMS_PER_PAGE):
                chunk = capped[chunk_idx : chunk_idx + _ITEMS_PER_PAGE]
                page_in_sec = chunk_idx // _ITEMS_PER_PAGE
                if page_in_sec == 0:
                    filename = f"{base_name}.png"
                    page_sub = subtitle
                else:
                    filename = f"{base_name}_p{page_in_sec + 1}.png"
                    page_sub = "ПРОДОЛЖЕНИЕ"
                page_jobs.append(
                    (
                        filename,
                        title,
                        page_sub,
                        chunk,
                        accent,
                        chunk_idx + 1,
                        page_in_sec == 0,
                    )
                )

        total_pages = len(page_jobs)
        for page_num, (
            filename,
            title,
            subtitle,
            items,
            accent,
            start_num,
            has_lead,
        ) in enumerate(page_jobs, start=1):
            img_bytes = self._render_single_page(
                issue=issue,
                fonts=fonts,
                section_title=title,
                section_subtitle=subtitle,
                items=items,
                accent=accent,
                is_cover_page=(page_num == 1),
                page_num=page_num,
                total_pages=total_pages,
                start_num=start_num,
                has_lead=has_lead,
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
        is_cover_page: bool,
        page_num: int,
        total_pages: int,
        start_num: int = 1,
        has_lead: bool = True,
    ) -> bytes:
        visible_items = items[:_ITEMS_PER_PAGE]
        lead_img_w = _INNER_W - 48
        decoded_photos: list[Image.Image | None] = [
            _decode_rounded_photo(
                item.image_bytes,
                (lead_img_w, 280) if (has_lead and idx == 1) else (200, 152),
                radius=14 if (has_lead and idx == 1) else 12,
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
            is_cover_page=is_cover_page,
            page_num=page_num,
            total_pages=total_pages,
            paint_images=False,
            start_num=start_num,
            has_lead=has_lead,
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
            is_cover_page=is_cover_page,
            page_num=page_num,
            total_pages=total_pages,
            paint_images=True,
            start_num=start_num,
            has_lead=has_lead,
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
        is_cover_page: bool,
        page_num: int,
        total_pages: int,
        paint_images: bool,
        start_num: int = 1,
        has_lead: bool = True,
    ) -> int:
        draw = ImageDraw.Draw(canvas)
        now = issue.now

        if is_cover_page:
            y = self._paint_cover_masthead(draw, fonts, now)
        else:
            y = 34
            date_upper = (
                f"{_WEEKDAYS_UPPER_RU[now.weekday()]} · "
                f"{now.day:02d} {_MONTHS_GEN_RU[now.month]} {now.year}"
            )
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

        for idx, item in enumerate(items[:_ITEMS_PER_PAGE], start=1):
            is_lead = has_lead and idx == 1
            y = self._paint_news_card(
                canvas=canvas,
                draw=draw,
                fonts=fonts,
                item=item,
                photo=decoded_photos[idx - 1],
                num=start_num + idx - 1,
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
