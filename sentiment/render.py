"""HTML for the highlighted review and the word weights."""
from html import escape

# See-through colors keep the text readable in Streamlit's light and dark themes.
TOWARD, AWAY = "37, 125, 224", "236, 70, 71"
SMALLEST_SHOWN = 0.01


def color(weight, strongest):
    strength = 0.12 + 0.5 * abs(weight) / strongest
    return f"rgba({TOWARD if weight > 0 else AWAY}, {strength:.2f})"


def highlight(review, decision):
    """The review with each word shaded by its weight."""
    strongest = max(abs(decision.weights).max(), SMALLEST_SHOWN)
    parts, position = [], 0
    for word, weight in zip(decision.words, decision.weights):
        parts.append(escape(review[position : word.start]))
        text = escape(review[word.start : word.end])
        if abs(weight) >= SMALLEST_SHOWN:
            text = (
                f'<mark title="{weight:+.0%}" style="background:{color(weight, strongest)};'
                f'color:inherit;border-radius:4px;padding:2px 4px">{text}</mark>'
            )
        parts.append(text)
        position = word.end
    parts.append(escape(review[position:]))
    return f'<div style="line-height:2;white-space:pre-wrap">{"".join(parts)}</div>'


def weight_bars(words):
    """One bar per word: right of the line is toward the choice, left is away from it."""
    strongest = max((abs(weight) for _, weight in words), default=0) or 1
    rows = []
    for word, weight in words:
        width = 50 * abs(weight) / strongest
        left = 50 if weight > 0 else 50 - width
        fill = TOWARD if weight > 0 else AWAY
        rows.append(
            f'<tr><td style="padding:4px 12px 4px 0;text-align:right">{escape(word)}</td>'
            '<td style="width:65%"><div style="position:relative;height:16px">'
            '<div style="position:absolute;left:50%;top:-4px;bottom:-4px;width:1px;'
            'background:rgba(128,128,128,.5)"></div>'
            f'<div style="position:absolute;left:{left:.1f}%;width:{width:.1f}%;height:16px;'
            f'background:rgb({fill});border-radius:3px"></div></div></td>'
            f'<td style="padding:4px 0 4px 12px;font-variant-numeric:tabular-nums">{weight:+.0%}</td></tr>'
        )
    return f'<table style="width:100%;border:0">{"".join(rows)}</table>'


def key(choice):
    def item(rgb, text):
        return (
            f'<span style="background:rgba({rgb},.4);border-radius:4px;padding:2px 8px;'
            f'margin-right:8px">{escape(text)}</span>'
        )

    return item(TOWARD, f"pushed toward {choice}") + item(AWAY, f"pushed away from {choice}")
