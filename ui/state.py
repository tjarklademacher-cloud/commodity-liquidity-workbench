"""Session state that must survive closed tabs.

Only the open tab is drawn. Streamlit forgets the state of every widget that is not drawn, so two things are kept
here: plain widget values (assigned again at the start of each run) and the edits of the data editors (folded into their canonical frames once their tab is closed).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

# canonical frame, editor key prefix, frame used by callers that want the edited values
EDITORS: tuple[tuple[str, str], ...] = (("inventory_df", "inv_editor"), ("receivables_df", "ar_editor"),
                                        ("margin_df", "margin_editor"), ("basis_df", "basis_editor"))


def keep_widget_values(defaults: Mapping[str, Any], always_drawn: frozenset[str] = frozenset()) -> None:
    """Keep the value of every known widget, drawn or not.

    When a widget is not drawn, Streamlit drops its state and an older value assigned through the API can come back.
    Assigning the current value at the start of each run prevents both. Widgets that are on screen in every run are
    left alone, so a slow run can never push an old value into a control the user is still moving.
    """
    ss = st.session_state
    for key, default in defaults.items():
        if key not in ss:
            ss[key] = list(default) if isinstance(default, list) else default
        elif key not in always_drawn:
            ss[key] = ss[key]


def editor_state(prefix: str) -> Mapping[str, Any]:
    ss = st.session_state
    state = ss.get(f"{prefix}_{ss.get('editor_nonce', 0)}")
    return state if isinstance(state, Mapping) else {}


def has_edits(prefix: str) -> bool:
    state = editor_state(prefix)
    return any(state.get(k) for k in ("edited_rows", "added_rows", "deleted_rows"))


def apply_edits(df: pd.DataFrame, state: Mapping[str, Any]) -> pd.DataFrame:
    """The frame with an editor's pending changes: edited cells, then deleted rows, then added rows."""
    out = df.copy()
    for row, changes in dict(state.get("edited_rows") or {}).items():
        idx = int(row)
        if idx >= len(out):
            continue
        for col, val in dict(changes).items():
            if col in out.columns:
                if pd.api.types.is_bool_dtype(out[col]):
                    val = bool(val)
                elif pd.api.types.is_numeric_dtype(out[col]):
                    val = pd.to_numeric(val, errors="coerce") if val is not None else float("nan")
                    if pd.api.types.is_integer_dtype(out[col]) and not float(val).is_integer():
                        out[col] = out[col].astype("Float64")
                out.loc[out.index[idx], col] = val
    gone = [int(i) for i in state.get("deleted_rows") or [] if int(i) < len(out)]
    if gone:
        out = out.drop(index=out.index[gone])
    added = [{c: r.get(c) for c in out.columns} for r in state.get("added_rows") or []]
    if added:
        rows = [*out.astype(object).to_dict("records"), *added]
        out = pd.DataFrame(rows, columns=out.columns)
        for col in df.columns:
            if pd.api.types.is_bool_dtype(df[col]):
                out[col] = [bool(v) if v is not None and not pd.isna(v) else False for v in out[col]]
            elif pd.api.types.is_numeric_dtype(df[col]):
                out[col] = pd.to_numeric(out[col], errors="coerce").astype("Float64")
    return out.reset_index(drop=True) if gone or added else out


def current_frame(canonical: str, prefix: str) -> pd.DataFrame:
    """Canonical frame plus whatever is pending in its editor, whether or not the editor is on screen."""
    return apply_edits(st.session_state[canonical], editor_state(prefix))


def commit_pending_edits(ss: Any = None) -> None:
    """Make the current editor contents canonical. Callers must bump `editor_nonce` afterwards."""
    ss = st.session_state if ss is None else ss
    for canonical, prefix in EDITORS:
        if canonical in ss and has_edits(prefix):
            ss[canonical] = current_frame(canonical, prefix)


def commit_closed_editors(open_editors: set[str]) -> None:
    """Before drawing: if an editor with edits is about to disappear, fold its edits into the canonical frame.

    Never runs for an editor that is on screen, because writing its own output back would reset it while the user
    is typing.
    """
    ss = st.session_state
    if any(has_edits(prefix) and prefix not in open_editors for _, prefix in EDITORS):
        commit_pending_edits(ss)
        ss["editor_nonce"] = ss.get("editor_nonce", 0) + 1
