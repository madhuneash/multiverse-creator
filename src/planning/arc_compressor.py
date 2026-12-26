"""Deterministic pacing maths: distributes the story over exactly N chapters.

The LLM never decides how many chapters exist, where acts turn, when guests arrive or when powers
grow. It only fills in the story for slots computed here.
"""
from __future__ import annotations

from src.models import ChapterSlot, PacingPlan

ACT_SHARES = (0.20, 0.50, 0.30)


def split_acts(n: int) -> tuple[int, int, int]:
    """Largest-remainder split of n chapters into 20/50/30, at least one chapter each."""
    if n < 3:
        raise ValueError("A three-act story needs at least 3 chapters")
    exact = [n * s for s in ACT_SHARES]
    sizes = [max(1, int(x + 1e-9)) for x in exact]
    # Ties favour Act III, so short books still get room for a proper ending.
    order = sorted(range(3), key=lambda i: (-round(exact[i] - int(exact[i] + 1e-9), 6), -i))
    i = 0
    while sum(sizes) < n:
        sizes[order[i % 3]] += 1
        i += 1
    while sum(sizes) > n:
        sizes[sizes.index(max(sizes))] -= 1
    return sizes[0], sizes[1], sizes[2]


def density_for(n: int) -> tuple[str, int, int, int]:
    """(density, max subplots, main-book cast size, guests per book) for a chapter count."""
    if n <= 10:
        return "compressed", 1, 3, 1
    if n <= 20:
        return "standard", 2, 4, 2
    if n <= 40:
        return "expanded", 4, 5, 3
    return "epic", 6, 6, 4


def _spread(count: int, start: int, end: int) -> list[int]:
    """`count` positions spread evenly over the inclusive range start..end."""
    if count <= 0:
        return []
    if count == 1:
        return [start]
    return [round(start + i * (end - start) / (count - 1)) for i in range(count)]


def compress_arc(n: int, themes: list[str], arrivals: list[str], has_powers: bool) -> PacingPlan:
    """Compute the fixed skeleton for n chapters.

    arrivals: guest and custom characters in order of importance.
    """
    a1, a2, a3 = split_acts(n)
    act2_start, act3_start = a1 + 1, a1 + a2 + 1
    midpoint = a1 + (a2 + 1) // 2
    # The climax sits late in Act III but always leaves the final chapter for resolution.
    climax = min(n - 1, act3_start + max(0, round(a3 * 0.6) - 1)) if a3 > 1 else n
    density, subplots, _, _ = density_for(n)

    # Guests arrive from late Act I and are all on the board by the midpoint.
    arrive: dict[int, list[str]] = {}
    first = max(1, a1)
    for name, ch in zip(arrivals, _spread(len(arrivals), first, max(first, midpoint))):
        arrive.setdefault(ch, []).append(name)

    milestones: list[int] = []
    if has_powers:
        want = max(2, min(12, round(n / 4)))
        milestones = sorted(set(_spread(want, 1, climax)))

    slots = []
    for c in range(1, n + 1):
        act = 1 if c < act2_start else 2 if c < act3_start else 3
        if c == n:
            phase = "Resolution: every thread closed" if c != climax else "Climax and resolution"
        elif c == climax:
            phase = "Climax: the decisive confrontation"
        elif c > climax:
            phase = "Falling action"
        elif c == 1:
            phase = "Opening: protagonist, world and want"
        elif act == 1:
            phase = "End of Act I: point of no return" if c == a1 else "Setup"
        elif c == midpoint and a2 >= 3:
            phase = "Midpoint reversal"
        elif c == act3_start - 1 and a2 >= 2:
            phase = "Lowest point: apparent defeat"
        elif act == 2:
            phase = "Rising conflict" if c < midpoint else "Stakes tighten"
        else:
            phase = "Convergence toward the climax"
        if c <= climax:
            tension = round(3 + 7 * (c - 1) / max(1, climax - 1))
        else:
            tension = round(6 - 4 * (c - climax - 1) / max(1, n - climax))
        slots.append(ChapterSlot(
            chapter_num=c, act=act, phase=phase, tension=max(1, min(10, tension)),
            theme=themes[min(len(themes) - 1, (c - 1) * len(themes) // n)] if themes else "",
            introduces=arrive.get(c, []),
            power_milestone=milestones.index(c) + 1 if c in milestones else 0,
        ))
    return PacingPlan(
        target_chapters=n, act_lengths=(a1, a2, a3), density=density,
        max_subplots=subplots, power_milestones=len(milestones), slots=slots,
    )
