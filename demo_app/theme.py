"""Hệ thống Design Tokens, CSS và Components theo ngôn ngữ Microsoft FreeHand (vở kẻ ô ly + mực vẽ tay)."""

from __future__ import annotations

import html
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

INK = "#25282e"
MUTED = "#636872"
HAIR = "#d5d9df"
GRID = "#e3ebf6"
ACCENT_RED = "#e5383f"
FH_MAGENTA = "#d92a5e"
FH_CORAL = "#f8436f"
FH_YELLOW = "#ffe872"
GRAY_LIGHT = "#eef0f3"
GRAY_MID = "#c7ccd3"
GRAY_DARK = "#8b919b"


def inject_freehand_css() -> None:
    """Nạp font hỗ trợ tiếng Việt (Playpen Sans, Newsreader, JetBrains Mono) và CSS giấy kẻ ô FreeHand."""
    st.markdown(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Playpen+Sans:wght@500;700&display=swap" rel="stylesheet">

        <svg width="0" height="0" style="position:absolute;pointer-events:none;" aria-hidden="true">
          <defs>
            <filter id="fh-rough" x="-10%" y="-10%" width="120%" height="120%">
              <feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="2" seed="7" result="noise"/>
              <feDisplacementMap in="SourceGraphic" in2="noise" scale="3.0" xChannelSelector="R" yChannelSelector="G"/>
            </filter>
            <linearGradient id="fh-rainbow" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="#ff8a2a"/>
              <stop offset="22%" stop-color="#ff4a4a"/>
              <stop offset="44%" stop-color="#ff4d8d"/>
              <stop offset="64%" stop-color="#d43dd0"/>
              <stop offset="82%" stop-color="#7a4dff"/>
              <stop offset="100%" stop-color="#3a78ff"/>
            </linearGradient>
          </defs>
        </svg>

        <style>
          :root {
            --bg: #ffffff;
            --grid: #e3ebf6;
            --ink: #25282e;
            --muted: #636872;
            --hair: #d5d9df;
            --accent: #e5383f;
            --fh: #d92a5e;
            --fhbar: #f8436f;
            --hl: #ffe872;
            --fhg: linear-gradient(90deg, #ff8a2a 0%, #ff4a4a 22%, #ff4d8d 42%, #d43dd0 58%, #7a4dff 76%, #3a78ff 100%);
            --hand: "Playpen Sans", "Caveat", cursive;
            --ui: "Newsreader", Georgia, serif;
            --mono: "JetBrains Mono", ui-monospace, monospace;
          }

          /* Nền giấy kẻ ô ly 26px x 26px */
          html, body, [data-testid="stAppViewContainer"], .stApp {
            background-color: var(--bg) !important;
            background-image:
              linear-gradient(var(--grid) 1px, transparent 1px),
              linear-gradient(90deg, var(--grid) 1px, transparent 1px) !important;
            background-size: 26px 26px !important;
            color: var(--ink) !important;
            font-family: var(--ui) !important;
          }

          [data-testid="stHeader"] {
            height: 39px !important;
            min-height: 39px !important;
            background: rgba(255, 255, 255, 0.88) !important;
            backdrop-filter: blur(4px);
            border-bottom: 1px solid var(--grid);
            padding-top: 0 !important;
            padding-bottom: 0 !important;
          }

          .fh-community-header {
            position: fixed;
            top: 3px;
            /* Shift left by five 26px grid squares when space permits. */
            right: clamp(125px, calc(100vw - 595px), 255px);
            z-index: 2147483000;
            width: clamp(300px, calc(100vw - 550px), 680px);
            height: 33px;
            display: grid;
            grid-auto-flow: column;
            grid-auto-columns: calc((100% - 28px) / 5);
            column-gap: 7px;
            align-items: center;
            overflow-x: auto;
            overflow-y: hidden;
            overscroll-behavior-x: contain;
            scroll-snap-type: x mandatory;
            scrollbar-width: thin;
            background: #fff;
            box-shadow: 0 0 0 1px #e5e7eb;
            border-radius: 3px;
            container-type: inline-size;
          }
          .fh-community-header::-webkit-scrollbar { height: 4px; }
          .fh-community-header::-webkit-scrollbar-thumb { background: #b5bfcb; border-radius: 4px; }
          .fh-community-chip {
            scroll-snap-align: start;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 4px;
            padding: 2px 0;
            border: 1px solid var(--community-color);
            border-radius: 999px;
            background: #fff;
            white-space: nowrap;
            font: 11.5px/16px var(--mono);
            color: var(--ink);
          }
          .fh-community-chip b { color: var(--community-color); }
          .fh-community-chip b::before { content: "● "; }
          @container (max-width: 635px) {
            .fh-community-chip { font-size: 10px; }
            .fh-community-chip b::before { content: none; }
          }
          @container (max-width: 550px) {
            .fh-community-chip span { display: none; }
          }
          @media (max-width: 720px) {
            .fh-community-header { width: calc(100vw - 185px); }
          }
          @media (max-width: 440px) {
            .fh-community-header { column-gap: 2px; grid-auto-columns: calc((100% - 8px) / 5); }
            .fh-community-chip { font-size: 9px; }
          }

          [data-testid="stSidebar"] {
            background-color: #fbfcfe !important;
            border-right: 1px solid var(--hair) !important;
          }
          [data-testid="stSidebarContent"] {
            height: 100vh !important;
            overflow-y: auto !important;
          }
          [data-testid="stSidebarUserContent"] {
            overflow-y: visible !important;
            padding-top: 0 !important;
          }
          [data-testid="stSidebar"] p,
          [data-testid="stSidebar"] label,
          [data-testid="stSidebar"] .stMarkdown,
          [data-testid="stSidebar"] input,
          [data-testid="stSidebar"] button {
            font-family: var(--ui);
          }
          [data-testid="stSidebar"] h1,
          [data-testid="stSidebar"] h2,
          [data-testid="stSidebar"] h3 {
            font-family: var(--hand) !important;
            color: var(--ink) !important;
          }
          [data-testid="stSidebar"] .chatrag-brand {
            display: flex;
            align-items: center;
            gap: 9px;
            margin: -8px 0 8px;
            padding: 2px 4px 8px;
            color: #172b46;
            font-family: "Segoe UI", Arial, sans-serif;
            font-size: 22px;
            font-weight: 650;
            letter-spacing: -0.4px;
          }
          [data-testid="stSidebar"] .chatrag-brand svg {
            display: block;
            width: 34px;
            height: 34px;
            flex: 0 0 34px;
          }

          .block-container:has(.st-key-graph_explore, .st-key-graph_analyze) {
            padding-top: 40px !important;
            padding-bottom: 0 !important;
          }
          @media (min-width: 800px) {
            /* Reserve room for the Streamlit header, tabs and bottom spacing. */
            .st-key-graph_explore > div:has(iframe) {
              display: flex;
              flex-direction: column;
              flex: 0 0 calc(100dvh - 124px);
            }
            .st-key-graph_explore [data-testid="stVerticalBlock"] { gap: 4px; }
            .st-key-graph_explore [data-testid="stElementContainer"]:has(iframe) {
              flex: 1 1 0 !important;
              min-height: 180px;
            }
            .st-key-graph_analyze .fh-kpi-grid {
              grid-template-columns: repeat(4, 1fr);
              margin: 0;
            }
            .st-key-graph_analyze .fh-kpi-card { padding: 4px 8px; }
            .st-key-graph_analyze .fh-table-wrap {
              max-height: clamp(95px, calc(50dvh - 185px), 30dvh) !important;
              overflow-y: auto;
            }
            .st-key-graph_analyze img { max-height: clamp(95px, calc(50dvh - 185px), 30dvh); object-fit: contain; }
            .st-key-graph_analyze hr { margin: 0; }
          }
          .block-container:has(.st-key-qa_toolbar) {
            padding-top: 48px !important;
            padding-bottom: 0 !important;
          }
          .st-key-qa_toolbar {
            justify-content: space-between;
            flex-wrap: nowrap;
          }
          [class*="st-key-qa_pages_"] {
            --qa-height: max(280px, calc(100dvh - 265px));
            height: var(--qa-height) !important;
            min-height: 0 !important;
            max-height: var(--qa-height) !important;
            overflow-y: auto;
            scrollbar-width: thin;
          }
          .qa-jump { font-size: 14px; }
          #qa-activated { scroll-margin-top: 0 !important; }
          [class*="st-key-qa_pages_"] div:has(iframe):not(:has([data-testid="stChatMessage"])) {
            min-height: 0 !important;
            max-height: calc(var(--qa-height) - 115px) !important;
          }
          [class*="st-key-qa_pages_"] [data-testid="stElementContainer"]:has(iframe),
          [class*="st-key-qa_pages_"] div:has(> iframe),
          [class*="st-key-qa_pages_"] iframe {
            height: calc(var(--qa-height) - 115px) !important;
          }
          [class*="st-key-qa_thread_"] {
            flex: 0 0 var(--qa-height) !important;
            height: var(--qa-height) !important;
            min-height: 0 !important;
            max-height: var(--qa-height) !important;
            overflow-y: auto;
            overflow-anchor: none;
            scrollbar-gutter: stable;
            padding-right: 6px;
          }
          [class*="st-key-qa_latest_"] {
            min-height: calc(var(--qa-height) - 8px);
          }
          [class*="st-key-qa_thread_"] [data-testid="stChatMessage"] {
            padding: 8px 12px;
            background: #f1f5fb;
          }
          [class*="st-key-qa_thread_"] .fh-paper-card {
            margin: 0;
            padding: 9px 12px;
          }
          [class*="st-key-qa_thread_"] .fh-card-title {
            font-size: 16px;
            margin: 0;
          }
          [class*="st-key-qa_thread_"] .fh-card-note {
            margin: 2px 0 0;
            white-space: nowrap;
            text-overflow: ellipsis;
            overflow: hidden;
          }
          .st-key-qa_history_panel hr { margin: 8px 0; }
          .st-key-qa_turns {
            max-height: 36vh;
            overflow-y: auto;
            scrollbar-width: thin;
          }
          .st-key-qa_turns button {
            justify-content: flex-start;
            padding: 6px 9px;
            border-radius: 7px;
          }
          .st-key-qa_turns button:hover { background: #edf2f8; }
          .st-key-qa_turns button:has([data-testid="stIconMaterial"]) {
            background: #fff0f4;
            box-shadow: inset 3px 0 var(--fh);
          }
          .st-key-qa_turns button div { min-width: 0; }
          .st-key-qa_turns button p {
            text-align: left;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 13px;
          }

          /* Điều hướng sidebar dễ nhìn và dễ bấm hơn */
          [data-testid="stSidebar"] [data-testid="stRadio"] label {
            min-height: 30px;
            padding: 3px 7px;
            margin: 1px 0;
            border: 1px solid transparent;
            border-radius: 6px;
            background: transparent;
            font-size: 14px !important;
            font-weight: 500;
            line-height: 1.2;
          }
          [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            color: var(--fh) !important;
            border-color: var(--fh);
            background: #fff5f7;
          }
          [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
            display: grid !important;
            grid-template-columns: 1fr;
            gap: 3px !important;
          }
          [data-testid="stSidebar"] [data-testid="stRadio"] > label {
            font-size: 12px !important;
            margin-bottom: 2px;
          }
          [data-testid="stSidebar"] .st-key-demo_page > label {
            display: none !important;
          }
          [data-testid="stSidebar"] [data-testid="stExpander"] summary {
            min-height: 30px;
            padding-top: 4px;
            padding-bottom: 4px;
            font-size: 13px;
          }
          [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.3rem;
          }
          [data-testid="stSidebar"] .fh-pill {
            display: inline-flex;
            align-items: center;
            width: 100%;
            box-sizing: border-box;
            margin: 1px 0;
            padding: 3px 7px;
            border-radius: 5px;
            font-size: 11px;
            line-height: 1.2;
          }
          [data-testid="stSidebar"] [data-testid="stRadio"] label {
            min-height: 28px;
            padding: 3px 6px;
            margin: 0;
            font-size: 12px !important;
          }

          [data-testid="stMain"] {
            scrollbar-gutter: stable;
          }
          .block-container {
            max-width: 1120px !important;
            padding-top: 4.1rem !important;
            padding-bottom: 4rem !important;
          }

          /* Typography cơ bản */
          p, li, label, .stMarkdown {
            font-family: var(--ui);
            color: var(--ink);
            font-size: 16.5px;
            line-height: 1.55;
          }
          [data-testid="stWidgetLabel"],
          [data-testid="stWidgetLabel"] p {
            font-size: 17.5px !important;
            font-weight: 600 !important;
            line-height: 1.35 !important;
          }
          code, pre {
            font-family: var(--mono) !important;
            font-size: 13px !important;
          }

          /* Che lưới dưới các widget nhập liệu & expander để chữ dễ đọc */
          div[data-baseweb="select"] > div,
          div[data-baseweb="textarea"] > textarea,
          div[data-baseweb="input"] > div,
          [data-testid="stExpander"],
          [data-testid="stFileUploader"] > section {
            background-color: #ffffff !important;
            border: 1px solid var(--hair) !important;
            border-radius: 8px !important;
            color: var(--ink) !important;
          }

          /* Tabs kiểu editorial tối giản với gạch chân #d92a5e */
          .stTabs [data-baseweb="tab-list"] {
            gap: 1.4rem;
            background: rgba(255, 255, 255, 0.92);
            border-bottom: 1.5px solid var(--hair);
            padding: 0 0.5rem;
            border-radius: 8px 8px 0 0;
          }
          .stTabs [data-baseweb="tab"] {
            font-family: var(--hand) !important;
            font-size: 16px !important;
            font-weight: 500 !important;
            color: var(--muted) !important;
            padding: 0.65rem 0.25rem !important;
            background: transparent !important;
            border: none !important;
          }
          .stTabs [aria-selected="true"] {
            color: var(--fh) !important;
            font-weight: 700 !important;
            border-bottom: 3px solid var(--fh) !important;
          }

          /* Nút bấm kiểu FreeHand */
          button[kind="primary"] {
            background-color: var(--fhbar) !important;
            color: #ffffff !important;
            border: 1.5px solid var(--ink) !important;
            border-radius: 8px !important;
            font-family: var(--hand) !important;
            font-size: 16px !important;
            font-weight: 700 !important;
            box-shadow: none !important;
          }
          button[kind="primary"]:hover {
            background-color: var(--fh) !important;
            border-color: var(--ink) !important;
          }
          button[kind="secondary"] {
            background-color: #ffffff !important;
            color: var(--ink) !important;
            border: 1px solid var(--hair) !important;
            border-radius: 8px !important;
            font-family: var(--ui) !important;
          }
          button[kind="secondary"]:hover {
            border-color: var(--fh) !important;
            color: var(--fh) !important;
          }

          /* Custom FreeHand Components */
          .fh-masthead {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 6px 0 14px 0;
            border-bottom: 1px solid var(--hair);
            margin-bottom: 0;
          }
          .fh-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            font-family: var(--ui);
            font-size: 18px;
            font-weight: 600;
            color: var(--ink);
          }
          .fh-meta-right {
            font-family: var(--mono);
            font-size: 12px;
            color: var(--muted);
            background: #ffffff;
            border: 1px solid var(--hair);
            border-radius: 999px;
            padding: 4px 12px;
          }

          .fh-hero {
            text-align: center;
            padding: 4px 10px;
          }
          .fh-h1 {
            font-family: var(--hand);
            font-weight: 700;
            font-size: clamp(34px, 4.8vw, 56px);
            line-height: 1.15;
            color: var(--ink);
            transform: rotate(-0.9deg);
            margin: 0 0 10px 0;
          }
          .fh-circled {
            position: relative;
            display: inline-block;
            padding: 0 12px;
            color: var(--accent);
          }
          .fh-circled svg {
            position: absolute;
            left: -4px;
            top: -6px;
            width: calc(100% + 8px);
            height: calc(100% + 14px);
            pointer-events: none;
            overflow: visible;
          }
          .fh-subtitle {
            font-family: var(--ui);
            font-size: 18px;
            color: var(--muted);
            max-width: 740px;
            margin: 6px auto 10px auto;
            line-height: 1.5;
          }
          .fh-rainbow-line {
            width: 220px;
            height: 12px;
            margin: 4px auto 0 auto;
            display: block;
          }

          .fh-sec-head {
            margin: 18px 0 14px 0;
            text-align: left;
          }
          .fh-sec-head.qa-section-heading {
            margin-top: 0;
            text-align: center;
          }
          .fh-h2 {
            font-family: var(--hand);
            font-weight: 700;
            font-size: clamp(23px, 2.8vw, 31px);
            line-height: 1.25;
            color: var(--ink);
            display: inline-block;
            margin: 0;
          }
          .fh-h2 span {
            background: linear-gradient(transparent 55%, var(--hl) 55%);
            padding: 0 6px;
            border-radius: 3px;
          }
          .fh-sec-sub {
            font-family: var(--ui);
            font-size: 14.5px;
            color: var(--muted);
            margin-top: 4px;
          }

          .fh-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
            gap: 14px;
            margin: 10px 0 18px 0;
          }
          .fh-kpi-card {
            background: #ffffff;
            border: 1px solid var(--hair);
            border-radius: 8px;
            padding: 12px 15px;
          }
          .fh-kpi-card.accent {
            border-color: var(--fhbar);
            border-top: 3px solid var(--fhbar);
          }
          .fh-kpi-label {
            font-family: var(--ui);
            font-size: 13.5px;
            color: var(--muted);
            margin-bottom: 4px;
          }
          .fh-kpi-val {
            font-family: var(--ui);
            font-weight: 600;
            font-size: 30px;
            line-height: 1.1;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums lining-nums;
            color: var(--ink);
          }
          .fh-kpi-sub {
            font-family: var(--mono);
            font-size: 11.5px;
            color: var(--muted);
            margin-top: 4px;
          }
          .fh-kpi-sub.rose {
            color: var(--fh);
            font-weight: 500;
          }

          .fh-paper-card {
            background: #ffffff;
            border: 1px solid var(--hair);
            border-radius: 8px;
            padding: 18px 20px;
            margin-bottom: 12px;
          }
          .fh-paper-card.baseline {
            border-top: 3px solid var(--muted);
          }
          .fh-paper-card.graphrag {
            border-top: 3px solid var(--fhbar);
          }
          .fh-paper-card.groundtruth {
            background: #fffdf2;
            border-color: #f3d977;
          }
          .fh-card-title {
            font-family: var(--hand);
            font-weight: 700;
            font-size: 21px;
            color: var(--ink);
            margin: 0 0 4px 0;
          }
          .fh-card-note {
            font-family: var(--mono);
            font-size: 11.5px;
            color: var(--muted);
            margin-bottom: 10px;
          }

          .fh-tag {
            display: inline-block;
            font-family: var(--mono);
            font-size: 11.5px;
            padding: 2px 9px;
            margin: 2px 5px 2px 0;
            border-radius: 999px;
            background: #ffffff;
            border: 1px solid var(--hair);
            color: var(--ink);
          }
          .fh-tag.rose {
            border-color: var(--fhbar);
            color: var(--fh);
            background: #fff5f8;
          }

          /* Bảng học thuật Booktabs */
          .fh-table-wrap {
            background: #ffffff;
            border: 1px solid var(--hair);
            border-radius: 8px;
            padding: 10px 12px;
            max-width: 100%;
            overflow-x: auto;
            -webkit-overflow-scrolling: touch;
            margin-bottom: 14px;
          }
          table.fh-booktabs {
            width: 100%;
            border-collapse: collapse;
            font-family: var(--ui);
            font-size: 13px;
            line-height: 1.38;
            font-variant-numeric: tabular-nums;
            background: #ffffff;
          }
          table.fh-booktabs thead th {
            text-align: left;
            font-weight: 600;
            color: var(--ink);
            padding: 7px 8px;
            border-top: 1.6px solid var(--ink);
            border-bottom: 1.2px solid var(--ink);
            background: #ffffff;
            white-space: nowrap;
          }
          table.fh-booktabs tbody td {
            padding: 6px 8px;
            color: var(--ink);
            border-bottom: 1px solid #eef0f3;
          }
          table.fh-booktabs tbody tr:last-child td {
            border-bottom: 1.6px solid var(--ink);
          }
          table.fh-booktabs tbody tr.fh-hl-row td {
            color: var(--fh);
            font-weight: 600;
            background: #fff8fa;
          }

          .fh-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-family: var(--mono);
            font-size: 11.5px;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid var(--hair);
            background: #ffffff;
            margin: 3px 0;
            width: 100%;
          }
          .fh-pill.ok { border-color: #10b981; color: #047857; }
          .fh-pill.warn { border-color: #f59e0b; color: #b45309; }
          .fh-pill.error { border-color: #ef4444; color: #b91c1c; }
          .fh-pill.rose { border-color: var(--fhbar); color: var(--fh); }
          .fh-pipeline-heading {
            display: flex;
            align-items: center;
            gap: 8px;
            min-height: 40px;
            line-height: 1.3;
            white-space: nowrap;
          }
          .fh-pipeline-heading strong { flex-shrink: 0; }
          .fh-pipeline-state { overflow: hidden; text-overflow: ellipsis; }
          .fh-pipeline-heading strong { font-size: 17px; }
          .fh-pipeline-state { font-size: 11px; font-weight: 600; white-space: nowrap; }
          .fh-pipeline-state.ok { color: #047857; }
          .fh-pipeline-state.warn { color: #b45309; }
          .fh-pipeline-state.error { color: #b91c1c; }
          .fh-pipeline-state.off { color: #64748b; }

          .fh-closing {
            text-align: center;
            margin: 32px auto 10px auto;
            padding: 18px 20px;
            max-width: 780px;
            font-family: var(--hand);
            font-weight: 700;
            font-size: clamp(22px, 2.8vw, 30px);
            line-height: 1.3;
            color: var(--ink);
            transform: rotate(-0.8deg);
          }
          .fh-closing em {
            font-style: normal;
            color: var(--accent);
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_masthead() -> None:
    """Thanh tiêu đề trên cùng tối giản kiểu FreeHand."""
    st.markdown(
        """
        <div class="fh-masthead">
          <div class="fh-brand">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <circle cx="5" cy="7" r="2.6" stroke="url(#fh-rainbow)" stroke-width="2"/>
              <circle cx="19" cy="6" r="2.6" stroke="url(#fh-rainbow)" stroke-width="2"/>
              <circle cx="12" cy="18" r="2.6" stroke="url(#fh-rainbow)" stroke-width="2"/>
              <path d="M7.3 8.2L16.5 6.4M6.5 9.2L10.6 15.8M17.6 8.3L13.3 15.8" stroke="#25282e" stroke-width="1.5" stroke-linecap="round"/>
            </svg>
            <span>GraphRAG · Data Mining Lab</span>
          </div>
          <div class="fh-meta-right">ICLR 2026 Replication · Corpus Nhà Nguyễn (74 bài · 80 câu)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Tiêu đề chính chữ viết tay kèm vòng tròn mực đỏ và nét cọ cầu vồng."""
    st.markdown(
        """
        <div class="fh-hero">
          <h1 class="fh-h1">
            Khi nào nên dùng
            <span class="fh-circled">Đồ thị?
              <svg viewBox="0 0 180 72" preserveAspectRatio="none" fill="none">
                <ellipse cx="90" cy="37" rx="84" ry="30" stroke="#e5383f" stroke-width="3.2" filter="url(#fh-rough)"/>
              </svg>
            </span>
            trong RAG
          </h1>
          <p class="fh-subtitle">
            Đối chứng thực nghiệm giữa <b>RAG thường (FAISS + Rerank)</b> và <b>GraphRAG</b>
            trên dữ liệu lịch sử Nhà Nguyễn tiếng Việt.
          </p>
          <svg class="fh-rainbow-line" viewBox="0 0 220 14" fill="none" aria-hidden="true">
            <path d="M6 9 C 58 2, 155 12, 214 5" stroke="url(#fh-rainbow)" stroke-width="5.5" stroke-linecap="round"/>
          </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str = "") -> None:
    """Tiêu đề mục chữ viết tay có vệt bút dạ quang màu vàng #ffe872."""
    safe_title = html.escape(title)
    sub_html = f"<div class='fh-sec-sub'>{html.escape(subtitle)}</div>" if subtitle else ""
    st.markdown(
        f"""
        <div class="fh-sec-head">
          <h2 class="fh-h2"><span>{safe_title}</span></h2>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[dict[str, Any]]) -> None:
    """Hàng số liệu lớn kiểu .margin của FreeHand (tabular-nums)."""
    cards_html = []
    for item in items:
        cls = "fh-kpi-card accent" if item.get("accent") else "fh-kpi-card"
        sub_cls = "fh-kpi-sub rose" if item.get("rose_sub") else "fh-kpi-sub"
        sub = html.escape(str(item.get("sub") or ""))
        sub_block = f"<div class='{sub_cls}'>{sub}</div>" if sub else ""
        cards_html.append(
            f"<div class='{cls}'>"
            f"<div class='fh-kpi-label'>{html.escape(str(item['label']))}</div>"
            f"<div class='fh-kpi-val'>{html.escape(str(item['value']))}</div>"
            f"{sub_block}"
            f"</div>"
        )
    st.markdown(f"<div class='fh-kpi-grid'>{''.join(cards_html)}</div>", unsafe_allow_html=True)


def render_booktabs_table(
    headers: list[str],
    rows: list[list[Any]],
    highlight_rows: Optional[set[int]] = None,
    max_height: Optional[int] = None,
    fixed_height: Optional[int] = None,
    top_margin: Optional[int] = None,
) -> None:
    """Bảng học thuật Booktabs (kẻ ngang mảnh, không kẻ dọc, highlight hàng bằng #d92a5e)."""
    hl = highlight_rows or set()
    th_html = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_rows = []
    for idx, row in enumerate(rows):
        tr_cls = " class='fh-hl-row'" if idx in hl else ""
        tds = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        body_rows.append(f"<tr{tr_cls}>{tds}</tr>")
    style_parts = []
    if fixed_height:
        style_parts.extend([f"height:{fixed_height}px", "overflow-y:auto", "box-sizing:border-box"])
    if max_height:
        style_parts.extend([f"max-height:{max_height}px", "overflow-y:auto"])
    if top_margin:
        style_parts.append(f"margin-top:{top_margin}px")
    scroll_style = f" style='{';'.join(style_parts)};'" if style_parts else ""
    st.markdown(
        f"<div class='fh-table-wrap'{scroll_style}><table class='fh-booktabs'>"
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>",
        unsafe_allow_html=True,
    )


def render_status_pills(items: list[tuple[str, str]]) -> None:
    """Hiển thị nhãn trạng thái gọn nhẹ trong Sidebar: (level, text)."""
    for level, text in items:
        cls = level if level in {"ok", "warn", "error", "rose"} else ""
        st.sidebar.markdown(
            f"<div class='fh-pill {cls}'>{html.escape(text)}</div>",
            unsafe_allow_html=True,
        )


def pipeline_status_html(name: str, state: str, detail: str = "") -> str:
    """Tiêu đề pipeline và trạng thái cùng một dòng trong sidebar."""
    labels = {
        "ready": ("ok", "🟢", "Sẵn sàng"),
        "starting": ("warn", "🟠", "Đang khởi động"),
        "error": ("error", "🔴", "Lỗi"),
        "off": ("off", "⚪", "Tắt"),
    }
    cls, icon, label = labels[state]
    title = f" title='{html.escape(detail, quote=True)}'" if detail else ""
    return (
        "<div class='fh-pipeline-heading'>"
        f"<strong>{html.escape(name)}</strong>"
        f"<span class='fh-pipeline-state {cls}' role='status'{title}>{icon} {label}</span>"
        "</div>"
    )


def render_closing_quote() -> None:
    """Câu kết trích dẫn kiểu 'The lesson' của FreeHand."""
    st.markdown(
        """
        <div class="fh-closing">
          “Tra cứu đơn giản thì RAG thường đã đủ rẻ và trúng;
          nhưng khi câu hỏi đòi hỏi <em>nối nhiều mảnh tri thức</em>, đồ thị mới thật sự lên tiếng.”
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.tick_params(colors=INK, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)


def make_cost_comparison_figure(
    rag_prompt: int,
    rag_comp: int,
    gr_prompt: int,
    gr_comp: int,
    rag_lat: float,
    gr_lat: float,
) -> plt.Figure:
    """Biểu đồ cột so sánh Token & Latency giữa RAG thường (xám) và GraphRAG (coral-pink)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.3), dpi=160, facecolor="#ffffff")
    _style_ax(ax1)
    _style_ax(ax2)

    systems = ["RAG thường", "GraphRAG"]
    x = np.arange(len(systems))
    w = 0.46

    # Token (Prompt + Completion)
    prompts = [rag_prompt, gr_prompt]
    comps = [rag_comp, gr_comp]
    ax1.bar(x, prompts, w, color=[GRAY_MID, FH_CORAL], edgecolor=INK, linewidth=1.3, label="Prompt")
    ax1.bar(x, comps, w, bottom=prompts, color=[GRAY_LIGHT, "#fda4af"], edgecolor=INK, linewidth=1.3, label="Completion")
    totals = [p + c for p, c in zip(prompts, comps)]
    for idx, tot in enumerate(totals):
        ax1.text(
            x[idx],
            tot + max(totals) * 0.03 + 10,
            f"{tot:,} tok",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold" if idx == 1 else "normal",
            color=FH_MAGENTA if idx == 1 else INK,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(systems, fontweight="bold")
    ax1.set_ylim(0, max(totals + [100]) * 1.22)
    ax1.set_title("Chi phí Token mỗi câu hỏi", fontsize=11, fontweight="bold", color=INK)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor=HAIR, fontsize=8.5)

    # Latency
    lats = [rag_lat, gr_lat]
    ax2.bar(x, lats, w, color=[GRAY_MID, FH_CORAL], edgecolor=INK, linewidth=1.3)
    for idx, lat in enumerate(lats):
        ax2.text(
            x[idx],
            lat + max(lats + [0.1]) * 0.04,
            f"{lat:.3f}s",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold" if idx == 1 else "normal",
            color=FH_MAGENTA if idx == 1 else INK,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(systems, fontweight="bold")
    ax2.set_ylim(0, max(lats + [0.5]) * 1.25)
    ax2.set_title("Thời gian phản hồi (giây)", fontsize=11, fontweight="bold", color=INK)

    fig.tight_layout()
    return fig


def make_degree_distribution_figure(degree_hist: dict[Any, int], avg_degree: float) -> plt.Figure:
    """Biểu đồ phân bố bậc đỉnh theo phong cách FreeHand."""
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=160, facecolor="#ffffff")
    _style_ax(ax)

    if degree_hist:
        xs = [int(k) for k in degree_hist.keys()]
        ys = list(degree_hist.values())
        ax.bar(xs, ys, color=GRAY_MID, edgecolor=INK, linewidth=1.2)
        ax.axvline(avg_degree, color=FH_MAGENTA, linestyle="--", linewidth=1.8, label=f"Bậc TB = {avg_degree:.2f}")
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor=HAIR, fontsize=9)
    ax.set_xlabel("Bậc đỉnh (số cạnh nối)", color=INK)
    ax.set_ylabel("Số thực thể", color=INK)
    ax.set_title("Phân bố bậc trong đồ thị tri thức", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def make_category_benchmark_figure(
    by_category: dict[str, dict[str, Any]],
    metric_key: str,
    metric_label: str,
) -> plt.Figure:
    """Biểu đồ nhóm cột theo 5 loại câu hỏi kiểu FreeHand (baselines xám vs GraphRAG coral-pink)."""
    fig, ax = plt.subplots(figsize=(6.0, 2.45), dpi=140, facecolor="#ffffff")
    _style_ax(ax)

    categories = list(by_category.keys())
    all_systems: list[str] = []
    for cat_map in by_category.values():
        for sys_name in cat_map.keys():
            if sys_name not in all_systems:
                all_systems.append(sys_name)

    x = np.arange(len(categories))
    n_sys = max(1, len(all_systems))
    width = min(0.25, 0.78 / n_sys)

    palette_map = {}
    neutral_shades = [GRAY_LIGHT, GRAY_MID, GRAY_DARK]
    neutral_idx = 0
    for s in all_systems:
        low = s.lower()
        if any(k in low for k in ("lightrag", "graph", "hippo")):
            palette_map[s] = FH_CORAL
        else:
            palette_map[s] = neutral_shades[neutral_idx % len(neutral_shades)]
            neutral_idx += 1

    is_pct = metric_key != "total_tokens"
    max_val = 0.0

    for i, sys_name in enumerate(all_systems):
        offset = (i - (n_sys - 1) / 2.0) * width
        vals = []
        for cat in categories:
            raw = by_category.get(cat, {}).get(sys_name, {}).get(metric_key)
            if raw is None:
                vals.append(0.0)
            else:
                v = float(raw) * 100.0 if is_pct else float(raw)
                vals.append(v)
                max_val = max(max_val, v)

        color = palette_map[sys_name]
        is_graph_sys = color == FH_CORAL
        bars = ax.bar(
            x + offset,
            vals,
            width * 0.94,
            label=sys_name,
            color=color,
            edgecolor=INK,
            linewidth=0.5,
        )
        for bar, v in zip(bars, vals):
            if v > 0:
                lbl = f"{v:.1f}" if is_pct else f"{v:,.0f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + max(max_val * 0.02, 1.0),
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="medium",
                    color=INK,
                )

    short_labels = [c.replace("_", "\n") for c in categories]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7, color=INK)
    ax.set_ylabel(metric_label, fontsize=7, color=INK)
    ax.set_ylim(0, max(max_val * 1.2, 10.0))
    ax.set_title(metric_label, loc="left", fontsize=9, fontweight="medium", color=INK, pad=4)
    ax.legend(frameon=False, ncol=len(all_systems), loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5)
    ax.tick_params(colors=INK, labelsize=7, pad=2)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.55)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.28)
    return fig
