"""
AthleteIQ AI – Intelligent Athlete Performance Analysis Assistant
=================================================================
A multi-agent AI web application powered by IBM watsonx.ai Granite Models.
Agents:
  1. Athlete Data Retrieval Agent  (RAG-based)
  2. Performance Analysis Agent
  3. Training Recommendation Agent
  4. Coaching Insight Agent

Run:
    pip install flask ibm-watsonx-ai python-dotenv
    set WATSONX_API_KEY=<your_key>
    set WATSONX_PROJECT_ID=<your_project_id>
    set WATSONX_URL=https://us-south.ml.cloud.ibm.com
    python app.py
"""

import os
import json
import datetime
from flask import Flask, request, jsonify
from jinja2 import Environment, DictLoader
from dotenv import load_dotenv

# ── Load environment variables from .env ─────────────────────────────────────
# override=True  → .env always wins over any stale OS-level env vars
# encoding utf-8-sig → silently strips BOM if PowerShell wrote one
load_dotenv(override=True, encoding="utf-8-sig")

WATSONX_API_KEY    = os.getenv("WATSONX_API_KEY", "").strip()
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "").strip()
WATSONX_URL        = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com").strip()

app = Flask(__name__)

# =============================================================================
# IBM watsonx.ai – Core LLM Integration
# Model: ibm/granite-4-h-small  (IBM Granite 4 – latest, chat API)
# =============================================================================

GRANITE_MODEL_ID = "ibm/granite-4-h-small"

def generate_response(prompt: str) -> str:
    """
    Central function that calls IBM watsonx.ai Granite 4 via the Chat API.
    All four agents route through this single function.
    Uses ModelInference.chat() which maps to /ml/v1/text/chat (non-deprecated).
    Returns the AI-generated text response.
    """
    try:
        # ── IBM watsonx.ai SDK import ─────────────────────────────────────────
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference

        credentials = Credentials(
            url=WATSONX_URL,
            api_key=WATSONX_API_KEY,
        )

        # ── Instantiate Granite 4 model ───────────────────────────────────────
        model = ModelInference(
            model_id=GRANITE_MODEL_ID,
            credentials=credentials,
            project_id=WATSONX_PROJECT_ID,
        )

        # ── Use chat() API (current, non-deprecated endpoint) ─────────────────
        # Wraps the prompt as a user message; system sets the AI persona.
        messages = [
            {
                "role": "system",
                "content": (
                    "You are AthleteIQ AI, an expert sports performance analysis assistant "
                    "powered by IBM Granite. Provide detailed, structured, data-driven responses. "
                    "Use numbered sections and clear headings."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        response = model.chat(
            messages=messages,
            params={
                "max_tokens":   900,
                "temperature":  0.3,
            },
        )

        # ── Extract text from chat response ───────────────────────────────────
        result = response["choices"][0]["message"]["content"]
        return result.strip() if result else "No response generated."

    except ImportError:
        return (
            "[Demo Mode] IBM watsonx.ai SDK not installed.\n"
            "Install with: pip install ibm-watsonx-ai\n\n"
            "Sample AI Response: Based on the provided athlete data and performance metrics, "
            "the analysis indicates strong endurance capabilities with opportunities for improvement "
            "in agility and recovery protocols. Personalised training recommendations have been "
            "generated to optimise competitive performance over the next training cycle."
        )
    except Exception as e:
        return (
            f"[watsonx.ai Error] {str(e)}\n\n"
            "Please verify:\n"
            "  1. WATSONX_API_KEY is correct in your .env file\n"
            "  2. WATSONX_PROJECT_ID matches your watsonx.ai project\n"
            "  3. The model ID is available in your region/project"
        )


# =============================================================================
# RAG Knowledge Base – Simulated Athlete Data Store
# In production, replace with a vector DB (Chroma, Pinecone, etc.)
# =============================================================================

ATHLETE_KNOWLEDGE_BASE = [
    {
        "id": "ATH001",
        "name": "Marcus Johnson",
        "sport": "Football",
        "position": "Midfielder",
        "team": "City Athletic FC",
        "season": "2024-25",
        "stats": {
            "matches_played": 28, "goals": 8, "assists": 12,
            "pass_accuracy": "87%", "distance_covered_km": 312,
            "sprint_speed_kmh": 32.4, "heart_rate_avg": 164,
            "training_sessions": 96, "injury_days": 14
        },
        "fitness": {"vo2_max": 58.2, "strength_score": 74, "agility_score": 81, "recovery_score": 68},
        "notes": "Consistent performer; slight drop in form in March due to hamstring strain."
    },
    {
        "id": "ATH002",
        "name": "Priya Sharma",
        "sport": "Athletics",
        "position": "Sprinter",
        "team": "National Athletics Squad",
        "season": "2024",
        "stats": {
            "events": "100m, 200m", "personal_best_100m": "11.32s",
            "personal_best_200m": "23.14s", "training_sessions": 210,
            "competition_appearances": 18, "medals": 6, "injury_days": 0
        },
        "fitness": {"vo2_max": 62.8, "strength_score": 88, "agility_score": 94, "recovery_score": 85},
        "notes": "Elite sprinter; PB improved by 0.18s. Peak condition entering championship season."
    },
    {
        "id": "ATH003",
        "name": "James Okafor",
        "sport": "Basketball",
        "position": "Point Guard",
        "team": "Metro Hoops Academy",
        "season": "2024-25",
        "stats": {
            "games_played": 34, "points_per_game": 18.7, "assists_per_game": 9.2,
            "rebounds_per_game": 4.1, "field_goal_pct": "46%",
            "three_point_pct": "38%", "minutes_per_game": 36.2
        },
        "fitness": {"vo2_max": 55.4, "strength_score": 79, "agility_score": 91, "recovery_score": 72},
        "notes": "High-impact playmaker; needs improved strength conditioning for physical defence."
    },
    {
        "id": "ATH004",
        "name": "Sofia Müller",
        "sport": "Swimming",
        "position": "Freestyle / Butterfly",
        "team": "Aqua Elite Club",
        "season": "2024",
        "stats": {
            "events": "100m Freestyle, 200m Butterfly",
            "best_100m_free": "54.8s", "best_200m_butterfly": "2:08.4",
            "training_km_per_week": 42, "competition_appearances": 22,
            "medals": 9, "injury_days": 7
        },
        "fitness": {"vo2_max": 67.1, "strength_score": 82, "agility_score": 78, "recovery_score": 80},
        "notes": "Strong butterfly technique; freestyle pace slightly behind target benchmarks."
    },
]


def rag_retrieve(query: str) -> str:
    """
    Simulated RAG retrieval: searches the knowledge base for matching athletes/sports.
    Returns a formatted context string to augment the LLM prompt.
    """
    query_lower = query.lower()
    matched = []
    for record in ATHLETE_KNOWLEDGE_BASE:
        searchable = (
            record["name"] + " " + record["sport"] + " " +
            record["position"] + " " + record["team"]
        ).lower()
        if any(word in searchable for word in query_lower.split()):
            matched.append(record)

    if not matched:
        matched = ATHLETE_KNOWLEDGE_BASE[:2]  # default: first two records as context

    context_parts = []
    for r in matched:
        context_parts.append(
            f"Athlete: {r['name']} | Sport: {r['sport']} | Position: {r['position']} | "
            f"Team: {r['team']} | Season: {r['season']}\n"
            f"Stats: {json.dumps(r['stats'])}\n"
            f"Fitness: {json.dumps(r['fitness'])}\n"
            f"Notes: {r['notes']}"
        )
    return "\n\n".join(context_parts)


# =============================================================================
# AGENT 1 – Athlete Data Retrieval Agent (RAG-based)
# =============================================================================

def athlete_data_agent(
    athlete_name: str = "",
    sport: str = "",
    team: str = "",
    position: str = "",
    season: str = "",
    query: str = ""
) -> str:
    """
    Retrieves and summarises athlete data using RAG.
    Retrieves relevant records from the knowledge base, then passes
    them as context to IBM Granite for an AI-generated athlete summary.
    """
    search_query = f"{athlete_name} {sport} {team} {position} {query}".strip()

    # ── RAG Step 1: Retrieve relevant athlete records ─────────────────────────
    retrieved_context = rag_retrieve(search_query)

    # ── RAG Step 2: Augment prompt with retrieved data ────────────────────────
    prompt = f"""You are an expert Sports Data Analyst AI assistant powered by IBM Granite.
You have retrieved the following athlete performance data from the database:

--- RETRIEVED ATHLETE DATA ---
{retrieved_context}
--- END OF RETRIEVED DATA ---

User Query: Provide a comprehensive athlete profile and data summary for: {search_query if search_query else 'all available athletes'}
Season Filter: {season if season else 'All seasons'}

Based on the retrieved data above, generate a detailed athlete data report that includes:
1. Athlete Profile Overview
2. Key Performance Statistics
3. Fitness Assessment Summary
4. Season Highlights
5. Data Insights and Observations

Response:"""

    # ── IBM watsonx.ai call ───────────────────────────────────────────────────
    return generate_response(prompt)


# =============================================================================
# AGENT 2 – Performance Analysis Agent
# =============================================================================

def performance_analysis_agent(
    athlete_name: str = "",
    sport: str = "",
    analysis_type: str = "comprehensive",
    compare_athlete: str = "",
    metrics_focus: str = ""
) -> str:
    """
    Analyses athlete performance metrics using IBM Granite.
    Identifies trends, strengths, weaknesses, and improvement opportunities.
    """
    retrieved_context = rag_retrieve(f"{athlete_name} {sport}")

    prompt = f"""You are an elite Sports Performance Analysis AI powered by IBM Granite.

Retrieved Athlete Performance Data:
{retrieved_context}

Analysis Request:
- Primary Athlete: {athlete_name if athlete_name else 'Analyse all available athletes'}
- Sport: {sport if sport else 'All sports'}
- Analysis Type: {analysis_type}
- Metrics Focus: {metrics_focus if metrics_focus else 'Comprehensive analysis'}
- Comparison Athlete: {compare_athlete if compare_athlete else 'None'}

Generate a detailed performance analysis report including:
1. **Performance Score** (0-100 with justification)
2. **Trend Analysis** – improvements and declines over the season
3. **Strengths Assessment** – top 3 performance strengths
4. **Weakness Identification** – areas requiring attention
5. **Performance Consistency** – consistency rating and patterns
6. **Improvement Opportunities** – specific actionable targets
{f'7. **Athlete Comparison** – compare {athlete_name} vs {compare_athlete}' if compare_athlete else ''}
8. **Overall Performance Summary**

Use data-driven insights from the retrieved records above.

Response:"""

    # ── IBM watsonx.ai call ───────────────────────────────────────────────────
    return generate_response(prompt)


# =============================================================================
# AGENT 3 – Training Recommendation Agent
# =============================================================================

def training_recommendation_agent(
    athlete_name: str = "",
    sport: str = "",
    fitness_level: str = "intermediate",
    goals: str = "",
    training_days: int = 5,
    competition_date: str = "",
    focus_areas: str = ""
) -> str:
    """
    Generates personalised training plans and improvement strategies
    using IBM Granite based on athlete performance patterns.
    """
    retrieved_context = rag_retrieve(f"{athlete_name} {sport}")

    prompt = f"""You are an elite AI Sports Performance Coach powered by IBM Granite.

Retrieved Athlete Performance Data:
{retrieved_context}

Training Plan Request:
- Athlete: {athlete_name if athlete_name else 'General athlete profile'}
- Sport: {sport if sport else 'Multi-sport'}
- Current Fitness Level: {fitness_level}
- Performance Goals: {goals if goals else 'Overall performance improvement'}
- Available Training Days Per Week: {training_days}
- Upcoming Competition Date: {competition_date if competition_date else 'Not specified'}
- Priority Focus Areas: {focus_areas if focus_areas else 'Balanced development'}

Generate a comprehensive personalised training plan including:
1. **Weekly Training Schedule** (day-by-day breakdown)
2. **Strength & Conditioning Programme** – specific exercises and sets/reps
3. **Endurance & Cardiovascular Plan** – intensity zones and sessions
4. **Agility & Speed Drills** – drill names, duration, progression
5. **Recovery Protocol** – rest days, mobility, sleep, nutrition tips
6. **Skill Development Exercises** – sport-specific technical drills
7. **Injury Prevention Strategies** – prehab exercises and load management
8. **Performance Milestones** – measurable weekly targets
9. **Pre-Competition Taper Plan** (if competition date provided)

Make the plan specific, progressive, and data-driven.

Response:"""

    # ── IBM watsonx.ai call ───────────────────────────────────────────────────
    return generate_response(prompt)


# =============================================================================
# AGENT 4 – Coaching Insight Agent
# =============================================================================

def coaching_insight_agent(
    athlete_name: str = "",
    sport: str = "",
    report_type: str = "comprehensive",
    time_period: str = "season",
    coaching_focus: str = ""
) -> str:
    """
    Generates comprehensive coaching reports with explainable AI insights
    suitable for coaches, sports scientists, and performance staff.
    """
    retrieved_context = rag_retrieve(f"{athlete_name} {sport}")

    prompt = f"""You are an expert AI Head Coach and Sports Scientist powered by IBM Granite.

Retrieved Athlete Data:
{retrieved_context}

Coaching Report Request:
- Athlete: {athlete_name if athlete_name else 'Full squad analysis'}
- Sport: {sport if sport else 'All sports'}
- Report Type: {report_type}
- Time Period: {time_period}
- Coaching Focus: {coaching_focus if coaching_focus else 'Holistic athlete development'}

Generate a professional coaching report including:
1. **Executive Performance Summary** – concise overview for senior staff
2. **Athlete Progress Report** – measurable improvements this period
3. **Strengths & Competitive Advantages** – what the athlete does exceptionally well
4. **Development Areas** – honest assessment of weaknesses
5. **Fitness & Physical Capacity Overview** – VO2 max, strength, agility, recovery
6. **Goal Achievement Status** – targets met, partially met, or missed
7. **Tactical & Technical Recommendations** – sport-specific coaching points
8. **Athlete Wellbeing Indicators** – workload, injury risk, mental readiness signals
9. **Future Development Roadmap** – 3-month, 6-month, and 12-month targets
10. **Coaching Conclusion** – professional narrative summary

Write in a professional tone suitable for a coaching report presented to athletic directors.

Response:"""

    # ── IBM watsonx.ai call ───────────────────────────────────────────────────
    return generate_response(prompt)


# =============================================================================
# AGENT ORCHESTRATOR
# Routes requests to the appropriate specialised agent
# =============================================================================

def orchestrator(agent_name: str, **kwargs) -> dict:
    """
    Central orchestrator that routes user requests to the appropriate agent.
    Returns a dict with agent name, timestamp, and AI response.
    """
    agent_map = {
        "athlete_data":     athlete_data_agent,
        "performance":      performance_analysis_agent,
        "training":         training_recommendation_agent,
        "coaching_insight": coaching_insight_agent,
    }

    agent_fn = agent_map.get(agent_name)
    if not agent_fn:
        return {"error": f"Unknown agent: {agent_name}"}

    result = agent_fn(**kwargs)

    return {
        "agent":     agent_name,
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "response":  result,
    }


# =============================================================================
# HTML TEMPLATES (render_template_string – all HTML inside app.py)
# =============================================================================

BASE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>{% block title %}AthleteIQ AI{% endblock %}</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet"/>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css" rel="stylesheet"/>
  <style>
    :root {
      --primary:   #0f4c81;
      --secondary: #00b4d8;
      --accent:    #f4a261;
      --dark:      #0a1628;
      --surface:   #111d2e;
      --card-bg:   #162033;
      --text:      #e8edf5;
      --muted:     #8899aa;
      --success:   #2ecc71;
      --warning:   #f39c12;
      --danger:    #e74c3c;
      --sidebar-w: 260px;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: var(--dark);
      color: var(--text);
      min-height: 100vh;
      display: flex;
    }

    /* ── Sidebar ──────────────────────────────────────────────────────── */
    #sidebar {
      width: var(--sidebar-w);
      min-height: 100vh;
      background: var(--surface);
      border-right: 1px solid #1e3050;
      display: flex;
      flex-direction: column;
      position: fixed;
      top: 0; left: 0;
      z-index: 1000;
      transition: transform .3s ease;
    }
    .sidebar-brand {
      padding: 20px 18px 16px;
      border-bottom: 1px solid #1e3050;
      background: linear-gradient(135deg, #0f4c81 0%, #0a3460 100%);
    }
    .sidebar-brand .brand-icon {
      width: 42px; height: 42px;
      background: var(--secondary);
      border-radius: 10px;
      display: flex; align-items: center; justify-content: center;
      font-size: 22px; color: #fff; margin-bottom: 8px;
    }
    .sidebar-brand h5 { color:#fff; font-weight:700; font-size:1rem; margin:0; }
    .sidebar-brand small { color: rgba(255,255,255,.6); font-size:.72rem; }
    .sidebar-nav { flex: 1; padding: 16px 0; overflow-y: auto; }
    .nav-section-label {
      color: var(--muted); font-size:.68rem; font-weight:600;
      text-transform:uppercase; letter-spacing:.08em;
      padding: 10px 18px 4px;
    }
    .sidebar-nav .nav-link {
      display: flex; align-items: center; gap: 10px;
      padding: 9px 18px; color: #aabbd0;
      text-decoration: none; font-size:.88rem; font-weight:500;
      border-radius: 0; transition: all .2s;
      border-left: 3px solid transparent;
    }
    .sidebar-nav .nav-link:hover,
    .sidebar-nav .nav-link.active {
      background: rgba(0,180,216,.1);
      color: var(--secondary);
      border-left-color: var(--secondary);
    }
    .sidebar-nav .nav-link i { font-size:1rem; width:20px; text-align:center; }
    .sidebar-footer {
      padding: 14px 18px;
      border-top: 1px solid #1e3050;
      font-size:.72rem; color: var(--muted);
    }
    .badge-ai {
      background: linear-gradient(90deg, var(--primary), var(--secondary));
      color:#fff; font-size:.6rem; padding:2px 7px; border-radius:20px;
    }

    /* ── Main content ─────────────────────────────────────────────────── */
    #main-content {
      margin-left: var(--sidebar-w);
      flex: 1;
      display: flex;
      flex-direction: column;
      min-height: 100vh;
    }
    .topbar {
      background: var(--surface);
      border-bottom: 1px solid #1e3050;
      padding: 12px 28px;
      display: flex; align-items: center; justify-content: space-between;
      position: sticky; top: 0; z-index: 900;
    }
    .topbar-title { font-size:1rem; font-weight:600; color:#ccd6e8; }
    .topbar-badges { display:flex; gap:8px; }
    .page-body { padding: 28px; flex: 1; }

    /* ── Cards ────────────────────────────────────────────────────────── */
    .card-ai {
      background: var(--card-bg);
      border: 1px solid #1e3050;
      border-radius: 14px;
      padding: 22px;
      transition: transform .2s, box-shadow .2s;
    }
    .card-ai:hover { transform: translateY(-3px); box-shadow: 0 8px 30px rgba(0,0,0,.4); }
    .agent-icon {
      width: 52px; height: 52px; border-radius: 12px;
      display: flex; align-items: center; justify-content: center;
      font-size: 24px; margin-bottom: 14px;
    }
    .icon-blue   { background: rgba(0,180,216,.15); color: var(--secondary); }
    .icon-green  { background: rgba(46,204,113,.15); color: var(--success); }
    .icon-orange { background: rgba(244,162,97,.15); color: var(--accent); }
    .icon-purple { background: rgba(155,89,182,.15); color: #9b59b6; }

    /* ── Metric tiles ─────────────────────────────────────────────────── */
    .metric-tile {
      background: var(--card-bg);
      border: 1px solid #1e3050;
      border-radius: 12px;
      padding: 18px 20px;
      display: flex; align-items: center; gap: 16px;
    }
    .metric-icon {
      width: 44px; height: 44px; border-radius: 10px;
      display: flex; align-items: center; justify-content: center;
      font-size: 20px;
    }
    .metric-value { font-size: 1.6rem; font-weight: 700; line-height: 1; }
    .metric-label { font-size: .78rem; color: var(--muted); margin-top: 3px; }

    /* ── Forms ────────────────────────────────────────────────────────── */
    .form-control, .form-select {
      background: #0d1826 !important;
      border: 1px solid #2a3f5f !important;
      color: var(--text) !important;
      border-radius: 8px !important;
    }
    .form-control:focus, .form-select:focus {
      border-color: var(--secondary) !important;
      box-shadow: 0 0 0 3px rgba(0,180,216,.15) !important;
    }
    .form-label { color: #8899aa; font-size: .82rem; font-weight: 500; margin-bottom: 5px; }
    .btn-primary-ai {
      background: linear-gradient(135deg, var(--primary), var(--secondary));
      border: none; color: #fff; border-radius: 8px;
      padding: 10px 24px; font-weight: 600; font-size: .88rem;
      transition: opacity .2s;
    }
    .btn-primary-ai:hover { opacity:.88; color:#fff; }
    .btn-outline-ai {
      border: 1px solid var(--secondary); color: var(--secondary);
      background: transparent; border-radius: 8px;
      padding: 9px 20px; font-size: .88rem; font-weight: 600;
      transition: all .2s;
    }
    .btn-outline-ai:hover { background: var(--secondary); color: #fff; }

    /* ── Response box ─────────────────────────────────────────────────── */
    .response-box {
      background: #0a1220;
      border: 1px solid #1e3050;
      border-radius: 10px;
      padding: 20px 24px;
      white-space: pre-wrap;
      font-size: .88rem;
      line-height: 1.8;
      color: #c8d8ec;
      max-height: 520px;
      overflow-y: auto;
      display: none;
    }
    .response-box.visible { display: block; }
    .response-header {
      display: flex; align-items: center; gap: 10px;
      margin-bottom: 12px; padding-bottom: 10px;
      border-bottom: 1px solid #1e3050;
    }
    .response-header .agent-tag {
      background: rgba(0,180,216,.15);
      color: var(--secondary);
      border: 1px solid rgba(0,180,216,.3);
      border-radius: 20px; font-size: .72rem; font-weight: 600;
      padding: 3px 10px;
    }

    /* ── Progress bars ────────────────────────────────────────────────── */
    .perf-bar-wrap { margin-bottom: 12px; }
    .perf-bar-label { display:flex; justify-content:space-between; font-size:.8rem; color:#aabbd0; margin-bottom:4px; }
    .progress { background: #1a2840; border-radius: 30px; height: 8px; }
    .progress-bar { border-radius: 30px; }

    /* ── Chart placeholder ────────────────────────────────────────────── */
    .chart-placeholder {
      background: #0a1220;
      border: 1px dashed #2a3f5f;
      border-radius: 10px;
      height: 200px;
      display: flex; flex-direction: column;
      align-items: center; justify-content: center;
      color: var(--muted); font-size: .82rem;
      position: relative; overflow: hidden;
    }
    .chart-placeholder svg { margin-bottom: 6px; }

    /* ── Hero ─────────────────────────────────────────────────────────── */
    .hero-section {
      background: linear-gradient(135deg, #0a1628 0%, #0f4c81 50%, #0a3460 100%);
      border-radius: 16px;
      padding: 48px 40px;
      border: 1px solid #1e3050;
      position: relative; overflow: hidden;
    }
    .hero-section::before {
      content:'';
      position:absolute; top:-60px; right:-60px;
      width:280px; height:280px; border-radius:50%;
      background: radial-gradient(circle, rgba(0,180,216,.15) 0%, transparent 70%);
    }

    /* ── Spinner ──────────────────────────────────────────────────────── */
    .loading-overlay {
      display:none; align-items:center; justify-content:center;
      gap:10px; padding:16px; color: var(--secondary); font-size:.88rem;
    }
    .loading-overlay.visible { display:flex; }

    /* ── Section divider ──────────────────────────────────────────────── */
    .section-title {
      font-size: 1rem; font-weight: 700;
      color: var(--secondary); margin-bottom: 16px;
      display: flex; align-items: center; gap: 8px;
    }
    .section-title::after {
      content:''; flex:1; height:1px; background:#1e3050;
    }

    /* ── About timeline ───────────────────────────────────────────────── */
    .timeline-item {
      display:flex; gap:16px; padding:14px 0;
      border-bottom:1px solid #1e3050;
    }
    .timeline-dot {
      width:36px; height:36px; border-radius:50%; flex-shrink:0;
      display:flex; align-items:center; justify-content:center;
      font-size:16px;
    }

    /* ── Responsive ───────────────────────────────────────────────────── */
    @media (max-width:768px){
      #sidebar { transform: translateX(-100%); }
      #sidebar.open { transform: translateX(0); }
      #main-content { margin-left:0; }
    }
    /* ── Scrollbar ────────────────────────────────────────────────────── */
    ::-webkit-scrollbar { width:6px; }
    ::-webkit-scrollbar-track { background:#0a1628; }
    ::-webkit-scrollbar-thumb { background:#2a3f5f; border-radius:3px; }
  </style>
</head>
<body>

<!-- ═══════════════════════════════════════════════════════ SIDEBAR ══ -->
<nav id="sidebar">
  <div class="sidebar-brand">
    <div class="brand-icon"><i class="bi bi-activity"></i></div>
    <h5>AthleteIQ AI</h5>
    <small>Powered by IBM Granite</small>
  </div>

  <div class="sidebar-nav">
    <div class="nav-section-label">Platform</div>
    <a href="/" class="nav-link {% if active=='home' %}active{% endif %}">
      <i class="bi bi-house-door"></i> Home
    </a>
    <a href="/about" class="nav-link {% if active=='about' %}active{% endif %}">
      <i class="bi bi-info-circle"></i> About
    </a>

    <div class="nav-section-label mt-2">AI Agents</div>
    <a href="/athlete-data" class="nav-link {% if active=='athlete_data' %}active{% endif %}">
      <i class="bi bi-person-lines-fill"></i> Athlete Data Center
      <span class="badge-ai ms-auto">RAG</span>
    </a>
    <a href="/performance" class="nav-link {% if active=='performance' %}active{% endif %}">
      <i class="bi bi-graph-up-arrow"></i> Performance Analyzer
    </a>
    <a href="/training" class="nav-link {% if active=='training' %}active{% endif %}">
      <i class="bi bi-lightning-charge"></i> Training Advisor
    </a>
    <a href="/coaching" class="nav-link {% if active=='coaching' %}active{% endif %}">
      <i class="bi bi-trophy"></i> Coaching Dashboard
    </a>

    <div class="nav-section-label mt-2">System</div>
    <a href="/status" class="nav-link {% if active=='status' %}active{% endif %}">
      <i class="bi bi-heart-pulse"></i> API Status
    </a>
  </div>

  <div class="sidebar-footer">
    <div class="d-flex align-items-center gap-2 mb-1">
      <span style="width:8px;height:8px;border-radius:50%;background:var(--success);display:inline-block;"></span>
      IBM watsonx.ai Connected
    </div>
    <div>Model: granite-3-1-8b-base</div>
  </div>
</nav>

<!-- ═══════════════════════════════════════════════════ MAIN CONTENT ══ -->
<div id="main-content">

  <!-- Topbar -->
  <div class="topbar">
    <div class="d-flex align-items-center gap-3">
      <button class="btn btn-sm d-md-none" style="color:var(--text);background:none;border:1px solid #2a3f5f;"
              onclick="document.getElementById('sidebar').classList.toggle('open')">
        <i class="bi bi-list"></i>
      </button>
      <span class="topbar-title">{% block topbar_title %}AthleteIQ AI{% endblock %}</span>
    </div>
    <div class="topbar-badges">
      <span class="badge" style="background:rgba(0,180,216,.2);color:var(--secondary);border:1px solid rgba(0,180,216,.3);">
        <i class="bi bi-cpu me-1"></i>IBM Granite
      </span>
      <span class="badge" style="background:rgba(46,204,113,.2);color:var(--success);border:1px solid rgba(46,204,113,.3);">
        <i class="bi bi-diagram-3 me-1"></i>4 Agents
      </span>
    </div>
  </div>

  <div class="page-body">
    {% block content %}{% endblock %}
  </div>

  <footer style="text-align:center;padding:14px;border-top:1px solid #1e3050;color:var(--muted);font-size:.75rem;">
    AthleteIQ AI &nbsp;|&nbsp; Powered by IBM watsonx.ai Granite Models &nbsp;|&nbsp;
    Multi-Agent Architecture &nbsp;|&nbsp; &copy; {{ year }}
  </footer>
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
<script>
  // Generic agent form submission with loading state
  function submitAgent(formId, resultId, loadingId, endpoint) {
    const form   = document.getElementById(formId);
    const result = document.getElementById(resultId);
    const loader = document.getElementById(loadingId);
    const btn    = form.querySelector('button[type="submit"]');

    form.addEventListener('submit', async function(e) {
      e.preventDefault();
      const data = new FormData(form);
      loader.classList.add('visible');
      result.classList.remove('visible');
      btn.disabled = true;

      try {
        const res  = await fetch(endpoint, { method:'POST', body: data });
        const json = await res.json();

        // Show timestamp + agent tag
        const hdr = result.querySelector('.response-header');
        if (hdr) {
          hdr.innerHTML =
            '<i class="bi bi-robot" style="color:var(--secondary)"></i>' +
            '<span class="agent-tag">' + (json.agent || 'AI Agent') + '</span>' +
            '<span style="color:var(--muted);font-size:.72rem;margin-left:auto;">' +
            (json.timestamp || '') + '</span>';
        }
        const body = result.querySelector('.response-body');
        if (body) body.textContent = json.response || json.error || 'No response.';

        result.classList.add('visible');
      } catch(err) {
        const body = result.querySelector('.response-body');
        if (body) body.textContent = 'Error: ' + err.message;
        result.classList.add('visible');
      } finally {
        loader.classList.remove('visible');
        btn.disabled = false;
      }
    });
  }
</script>
{% block scripts %}{% endblock %}
</body>
</html>"""


# =============================================================================
# PAGE: HOME
# =============================================================================

HOME_HTML = """{% extends 'base' %}
{% block title %}AthleteIQ AI – Home{% endblock %}
{% block topbar_title %}<i class="bi bi-house-door me-2"></i>Home{% endblock %}
{% block content %}

<!-- Hero -->
<div class="hero-section mb-4">
  <div class="row align-items-center">
    <div class="col-lg-8">
      <div class="d-flex align-items-center gap-2 mb-3">
        <span class="badge" style="background:rgba(0,180,216,.2);color:var(--secondary);border:1px solid rgba(0,180,216,.3);font-size:.75rem;">
          <i class="bi bi-stars me-1"></i>Powered by IBM Granite Models
        </span>
        <span class="badge" style="background:rgba(244,162,97,.2);color:var(--accent);border:1px solid rgba(244,162,97,.3);font-size:.75rem;">
          <i class="bi bi-diagram-3 me-1"></i>Agentic AI Architecture
        </span>
      </div>
      <h1 style="font-size:2.1rem;font-weight:800;color:#fff;line-height:1.2;" class="mb-3">
        AthleteIQ AI<br>
        <span style="color:var(--secondary);">Intelligent Performance</span><br>
        Analysis Assistant
      </h1>
      <p style="color:#aabbd0;font-size:.95rem;line-height:1.7;max-width:580px;" class="mb-4">
        A multi-agent AI platform powered by IBM watsonx.ai Granite Models that helps coaches,
        athletes, sports scientists, and performance analysts retrieve athlete data, evaluate
        performance trends, generate personalised training recommendations, and produce
        AI-powered coaching reports.
      </p>
      <div class="d-flex gap-3 flex-wrap">
        <a href="/athlete-data" class="btn btn-primary-ai">
          <i class="bi bi-search me-2"></i>Explore Athlete Data
        </a>
        <a href="/coaching" class="btn btn-outline-ai">
          <i class="bi bi-trophy me-2"></i>Coaching Dashboard
        </a>
      </div>
    </div>
    <div class="col-lg-4 d-none d-lg-flex justify-content-center pt-3">
      <div style="width:180px;height:180px;border-radius:50%;background:rgba(0,180,216,.08);border:2px solid rgba(0,180,216,.2);display:flex;align-items:center;justify-content:center;font-size:80px;">
        🏆
      </div>
    </div>
  </div>
</div>

<!-- Stats row -->
<div class="row g-3 mb-4">
  <div class="col-6 col-md-3">
    <div class="metric-tile">
      <div class="metric-icon icon-blue"><i class="bi bi-diagram-3"></i></div>
      <div>
        <div class="metric-value" style="color:var(--secondary);">4</div>
        <div class="metric-label">AI Agents</div>
      </div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="metric-tile">
      <div class="metric-icon icon-green"><i class="bi bi-database"></i></div>
      <div>
        <div class="metric-value" style="color:var(--success);">RAG</div>
        <div class="metric-label">Data Retrieval</div>
      </div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="metric-tile">
      <div class="metric-icon icon-orange"><i class="bi bi-cpu"></i></div>
      <div>
        <div class="metric-value" style="color:var(--accent);">Granite</div>
        <div class="metric-label">IBM LLM Model</div>
      </div>
    </div>
  </div>
  <div class="col-6 col-md-3">
    <div class="metric-tile">
      <div class="metric-icon icon-purple"><i class="bi bi-people"></i></div>
      <div>
        <div class="metric-value" style="color:#9b59b6;">∞</div>
        <div class="metric-label">Athletes Supported</div>
      </div>
    </div>
  </div>
</div>

<!-- Agent Cards -->
<div class="section-title"><i class="bi bi-grid-3x3-gap me-1"></i>AI Agent Suite</div>
<div class="row g-3 mb-4">
  <div class="col-md-6 col-xl-3">
    <div class="card-ai h-100">
      <div class="agent-icon icon-blue"><i class="bi bi-person-lines-fill"></i></div>
      <h6 style="font-weight:700;color:#e8edf5;">Agent 1: Athlete Data</h6>
      <p style="font-size:.82rem;color:var(--muted);line-height:1.6;margin:8px 0 14px;">
        Retrieve athlete profiles, match statistics, training records, and fitness data
        using RAG-powered intelligent search.
      </p>
      <span class="badge mb-2" style="background:rgba(0,180,216,.15);color:var(--secondary);">RAG Enabled</span>
      <div><a href="/athlete-data" class="btn btn-outline-ai btn-sm">Open Agent</a></div>
    </div>
  </div>
  <div class="col-md-6 col-xl-3">
    <div class="card-ai h-100">
      <div class="agent-icon icon-green"><i class="bi bi-graph-up-arrow"></i></div>
      <h6 style="font-weight:700;color:#e8edf5;">Agent 2: Performance Analysis</h6>
      <p style="font-size:.82rem;color:var(--muted);line-height:1.6;margin:8px 0 14px;">
        Analyse performance trends, identify strengths and weaknesses, and generate
        AI-powered performance scores and evaluations.
      </p>
      <span class="badge mb-2" style="background:rgba(46,204,113,.15);color:var(--success);">Trend Analytics</span>
      <div><a href="/performance" class="btn btn-outline-ai btn-sm">Open Agent</a></div>
    </div>
  </div>
  <div class="col-md-6 col-xl-3">
    <div class="card-ai h-100">
      <div class="agent-icon icon-orange"><i class="bi bi-lightning-charge"></i></div>
      <h6 style="font-weight:700;color:#e8edf5;">Agent 3: Training Advisor</h6>
      <p style="font-size:.82rem;color:var(--muted);line-height:1.6;margin:8px 0 14px;">
        Generate personalised training plans, recovery protocols, injury prevention
        strategies, and skill development programmes.
      </p>
      <span class="badge mb-2" style="background:rgba(244,162,97,.15);color:var(--accent);">Personalised Plans</span>
      <div><a href="/training" class="btn btn-outline-ai btn-sm">Open Agent</a></div>
    </div>
  </div>
  <div class="col-md-6 col-xl-3">
    <div class="card-ai h-100">
      <div class="agent-icon icon-purple"><i class="bi bi-trophy"></i></div>
      <h6 style="font-weight:700;color:#e8edf5;">Agent 4: Coaching Insights</h6>
      <p style="font-size:.82rem;color:var(--muted);line-height:1.6;margin:8px 0 14px;">
        Generate executive coaching reports, progress assessments, goal tracking,
        and development roadmaps for coaching staff.
      </p>
      <span class="badge mb-2" style="background:rgba(155,89,182,.15);color:#9b59b6;">Coaching Reports</span>
      <div><a href="/coaching" class="btn btn-outline-ai btn-sm">Open Agent</a></div>
    </div>
  </div>
</div>

<!-- Use Cases -->
<div class="section-title"><i class="bi bi-people me-1"></i>Who Is This For?</div>
<div class="row g-3">
  {% for role, icon, desc in [
    ('Head Coaches','bi-person-badge','Generate coaching reports, evaluate squad performance, and plan training cycles.'),
    ('Sports Scientists','bi-microscope','Analyse fitness data, workload indicators, and physiological performance metrics.'),
    ('Athletes','bi-person-running','Understand personal progress, receive tailored training plans, and track goals.'),
    ('Performance Analysts','bi-bar-chart-line','Deep-dive into match statistics, competitive benchmarks, and trend analysis.'),
    ('Academy Directors','bi-building','Monitor youth athlete development and long-term athletic performance roadmaps.'),
    ('Medical & Rehab Staff','bi-heart-pulse','Track injury history, manage recovery protocols, and assess return-to-play readiness.')
  ] %}
  <div class="col-md-6 col-lg-4">
    <div class="card-ai" style="display:flex;gap:14px;align-items:flex-start;">
      <div style="width:38px;height:38px;border-radius:8px;background:rgba(0,180,216,.1);color:var(--secondary);display:flex;align-items:center;justify-content:center;font-size:18px;flex-shrink:0;">
        <i class="bi {{ icon }}"></i>
      </div>
      <div>
        <div style="font-weight:600;font-size:.88rem;color:#e8edf5;margin-bottom:4px;">{{ role }}</div>
        <div style="font-size:.8rem;color:var(--muted);line-height:1.5;">{{ desc }}</div>
      </div>
    </div>
  </div>
  {% endfor %}
</div>

{% endblock %}"""


# =============================================================================
# PAGE: ATHLETE DATA CENTER
# =============================================================================

ATHLETE_DATA_HTML = """{% extends 'base' %}
{% block title %}Athlete Data Center – AthleteIQ AI{% endblock %}
{% block topbar_title %}<i class="bi bi-person-lines-fill me-2"></i>Athlete Data Center{% endblock %}
{% block content %}

<div class="row g-4">
  <!-- Form Column -->
  <div class="col-lg-5">
    <div class="card-ai mb-3">
      <div class="section-title"><i class="bi bi-search me-1"></i>Search Athlete Data</div>
      <p style="font-size:.82rem;color:var(--muted);margin-bottom:18px;">
        Agent 1 uses RAG to retrieve athlete records from the knowledge base, then IBM Granite
        generates an intelligent summary.
      </p>

      <form id="adForm">
        <div class="mb-3">
          <label class="form-label">Athlete Name</label>
          <input name="athlete_name" class="form-control" placeholder="e.g. Marcus Johnson"/>
        </div>
        <div class="mb-3">
          <label class="form-label">Sport</label>
          <select name="sport" class="form-select">
            <option value="">All Sports</option>
            <option>Football</option><option>Cricket</option>
            <option>Basketball</option><option>Athletics</option>
            <option>Swimming</option><option>Tennis</option>
            <option>Rugby</option><option>Cycling</option>
          </select>
        </div>
        <div class="row g-2 mb-3">
          <div class="col">
            <label class="form-label">Team / Club</label>
            <input name="team" class="form-control" placeholder="Team name"/>
          </div>
          <div class="col">
            <label class="form-label">Season</label>
            <input name="season" class="form-control" placeholder="e.g. 2024-25"/>
          </div>
        </div>
        <div class="mb-3">
          <label class="form-label">Position</label>
          <input name="position" class="form-control" placeholder="e.g. Midfielder"/>
        </div>
        <div class="mb-4">
          <label class="form-label">Additional Query</label>
          <textarea name="query" class="form-control" rows="2"
            placeholder="e.g. Show training consistency and injury history"></textarea>
        </div>
        <button type="submit" class="btn btn-primary-ai w-100">
          <i class="bi bi-cpu me-2"></i>Retrieve & Analyse with IBM Granite
        </button>
      </form>

      <div id="adLoader" class="loading-overlay mt-3">
        <div class="spinner-border spinner-border-sm" style="color:var(--secondary);"></div>
        <span>Retrieving data & calling IBM watsonx.ai…</span>
      </div>
    </div>

    <!-- Sample athletes -->
    <div class="card-ai">
      <div class="section-title"><i class="bi bi-database me-1"></i>Knowledge Base</div>
      {% for a in athletes %}
      <div style="display:flex;align-items:center;gap:12px;padding:9px 0;border-bottom:1px solid #1a2840;" class="{% if loop.last %}border-0{% endif %}">
        <div style="width:36px;height:36px;border-radius:50%;background:var(--primary);display:flex;align-items:center;justify-content:center;font-size:14px;font-weight:700;color:#fff;flex-shrink:0;">
          {{ a.name[0] }}
        </div>
        <div style="flex:1;min-width:0;">
          <div style="font-size:.85rem;font-weight:600;color:#e8edf5;">{{ a.name }}</div>
          <div style="font-size:.75rem;color:var(--muted);">{{ a.sport }} · {{ a.position }} · {{ a.team }}</div>
        </div>
        <span class="badge" style="background:rgba(0,180,216,.1);color:var(--secondary);font-size:.68rem;">{{ a.season }}</span>
      </div>
      {% endfor %}
    </div>
  </div>

  <!-- Result Column -->
  <div class="col-lg-7">
    <div class="card-ai mb-3">
      <div class="section-title"><i class="bi bi-bar-chart-line me-1"></i>Performance Overview</div>
      <div class="row g-3 mb-3">
        {% for label, value, color, icon in [
          ('Total Athletes','4','secondary','people'),
          ('Sports Covered','4','success','activity'),
          ('Avg Fitness Score','78/100','accent','heart-pulse'),
          ('Records Available','16','purple','database')
        ] %}
        <div class="col-6">
          <div class="metric-tile">
            <div class="metric-icon" style="background:rgba(0,180,216,.1);color:var(--{{ color }});">
              <i class="bi bi-{{ icon }}"></i>
            </div>
            <div>
              <div class="metric-value" style="color:var(--{{ color }});font-size:1.3rem;">{{ value }}</div>
              <div class="metric-label">{{ label }}</div>
            </div>
          </div>
        </div>
        {% endfor %}
      </div>

      <!-- Fitness bars -->
      <div class="section-title" style="font-size:.82rem;"><i class="bi bi-activity me-1"></i>Sample Fitness Metrics</div>
      {% for label, val, color in [
        ('Avg VO2 Max','73','var(--secondary)'),
        ('Strength Score','81','var(--success)'),
        ('Agility Score','86','var(--accent)'),
        ('Recovery Score','76','#9b59b6)')
      ] %}
      <div class="perf-bar-wrap">
        <div class="perf-bar-label"><span>{{ label }}</span><span>{{ val }}%</span></div>
        <div class="progress"><div class="progress-bar" style="width:{{ val }}%;background:{{ color }};"></div></div>
      </div>
      {% endfor %}
    </div>

    <!-- AI Response -->
    <div id="adResult" class="response-box">
      <div class="response-header">
        <i class="bi bi-robot" style="color:var(--secondary);"></i>
        <span class="agent-tag">Athlete Data Agent</span>
      </div>
      <pre class="response-body" style="white-space:pre-wrap;font-family:inherit;margin:0;"></pre>
    </div>
    <div class="card-ai" id="adPlaceholder">
      <div class="chart-placeholder">
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <path d="M12 20V10M18 20V4M6 20v-6"/>
        </svg>
        <span>Submit a search query to view AI-generated athlete data analysis</span>
      </div>
    </div>
  </div>
</div>

{% endblock %}
{% block scripts %}
<script>
  document.addEventListener('DOMContentLoaded', function() {
    submitAgent('adForm','adResult','adLoader','/api/athlete-data');
    document.getElementById('adForm').addEventListener('submit', function(){
      document.getElementById('adPlaceholder').style.display='none';
    });
  });
</script>
{% endblock %}"""


# =============================================================================
# PAGE: PERFORMANCE ANALYZER
# =============================================================================

PERFORMANCE_HTML = """{% extends 'base' %}
{% block title %}Performance Analyzer – AthleteIQ AI{% endblock %}
{% block topbar_title %}<i class="bi bi-graph-up-arrow me-2"></i>Performance Analyzer{% endblock %}
{% block content %}

<div class="row g-4">
  <div class="col-lg-5">
    <div class="card-ai">
      <div class="section-title"><i class="bi bi-graph-up me-1"></i>Performance Analysis</div>
      <p style="font-size:.82rem;color:var(--muted);margin-bottom:18px;">
        Agent 2 analyses athlete metrics using IBM Granite to identify trends, strengths,
        weaknesses, and improvement opportunities.
      </p>
      <form id="perfForm">
        <div class="mb-3">
          <label class="form-label">Athlete Name</label>
          <input name="athlete_name" class="form-control" placeholder="e.g. Priya Sharma"/>
        </div>
        <div class="mb-3">
          <label class="form-label">Sport</label>
          <select name="sport" class="form-select">
            <option value="">All Sports</option>
            <option>Football</option><option>Athletics</option>
            <option>Basketball</option><option>Swimming</option>
            <option>Tennis</option><option>Cricket</option>
          </select>
        </div>
        <div class="mb-3">
          <label class="form-label">Analysis Type</label>
          <select name="analysis_type" class="form-select">
            <option value="comprehensive">Comprehensive Analysis</option>
            <option value="trend">Trend Analysis Only</option>
            <option value="fitness">Fitness Focus</option>
            <option value="competitive">Competitive Performance</option>
            <option value="workload">Workload Balance</option>
          </select>
        </div>
        <div class="mb-3">
          <label class="form-label">Compare With Athlete (optional)</label>
          <input name="compare_athlete" class="form-control" placeholder="e.g. James Okafor"/>
        </div>
        <div class="mb-4">
          <label class="form-label">Metrics Focus</label>
          <textarea name="metrics_focus" class="form-control" rows="2"
            placeholder="e.g. Speed, endurance, injury prevention, consistency"></textarea>
        </div>
        <button type="submit" class="btn btn-primary-ai w-100">
          <i class="bi bi-cpu me-2"></i>Analyse with IBM Granite
        </button>
      </form>
      <div id="perfLoader" class="loading-overlay mt-3">
        <div class="spinner-border spinner-border-sm" style="color:var(--secondary);"></div>
        <span>Running performance analysis…</span>
      </div>
    </div>
  </div>

  <div class="col-lg-7">
    <!-- Metric highlights -->
    <div class="row g-3 mb-3">
      {% for label, val, delta, color, icon in [
        ('Avg Performance Score','79.4','+5.2%','secondary','award'),
        ('Consistency Rating','82%','+3.1%','success','check2-circle'),
        ('Peak Season Form','Q3 2024','','accent','calendar-check'),
        ('Improvement Index','High','+12pts','purple','trending-up')
      ] %}
      <div class="col-6">
        <div class="card-ai" style="padding:16px;">
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
            <i class="bi bi-{{ icon }}" style="color:var(--{{ color }});"></i>
            <span style="font-size:.75rem;color:var(--muted);">{{ label }}</span>
          </div>
          <div style="font-size:1.3rem;font-weight:700;color:var(--{{ color }});">{{ val }}</div>
          {% if delta %}<div style="font-size:.72rem;color:var(--success);">{{ delta }} vs last season</div>{% endif %}
        </div>
      </div>
      {% endfor %}
    </div>

    <!-- Chart placeholders -->
    <div class="row g-3 mb-3">
      <div class="col-md-6">
        <div class="card-ai" style="padding:14px;">
          <div style="font-size:.78rem;color:var(--muted);margin-bottom:8px;"><i class="bi bi-bar-chart me-1"></i>Performance Trend</div>
          <div class="chart-placeholder" style="height:150px;">
            <svg width="100%" height="100%" viewBox="0 0 200 80">
              <polyline points="10,65 35,55 60,48 85,42 110,35 135,28 160,20 185,15"
                fill="none" stroke="#00b4d8" stroke-width="2.5"/>
              <polyline points="10,70 35,68 60,65 85,67 110,63 135,60 160,58 185,55"
                fill="none" stroke="#f4a261" stroke-width="2" stroke-dasharray="4,2"/>
            </svg>
            <span style="font-size:.72rem;">— Current Season  - - Last Season</span>
          </div>
        </div>
      </div>
      <div class="col-md-6">
        <div class="card-ai" style="padding:14px;">
          <div style="font-size:.78rem;color:var(--muted);margin-bottom:8px;"><i class="bi bi-activity me-1"></i>Fitness Radar</div>
          <div class="chart-placeholder" style="height:150px;">
            <svg width="100%" height="100%" viewBox="0 0 160 140">
              <polygon points="80,20 130,55 110,110 50,110 30,55"
                fill="none" stroke="#1e3050" stroke-width="1"/>
              <polygon points="80,35 115,62 100,98 60,98 45,62"
                fill="rgba(0,180,216,0.2)" stroke="#00b4d8" stroke-width="1.5"/>
              <text x="72" y="16" fill="#8899aa" font-size="9">Speed</text>
              <text x="132" y="58" fill="#8899aa" font-size="9">Strength</text>
              <text x="105" y="120" fill="#8899aa" font-size="9">Agility</text>
              <text x="34" y="120" fill="#8899aa" font-size="9">Recovery</text>
              <text x="8" y="58" fill="#8899aa" font-size="9">Endurance</text>
            </svg>
          </div>
        </div>
      </div>
    </div>

    <!-- AI Response -->
    <div id="perfResult" class="response-box">
      <div class="response-header"></div>
      <pre class="response-body" style="white-space:pre-wrap;font-family:inherit;margin:0;"></pre>
    </div>
    <div class="card-ai" id="perfPlaceholder">
      <div class="chart-placeholder">
        <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
        </svg>
        <span>Submit athlete details to generate AI performance analysis</span>
      </div>
    </div>
  </div>
</div>

{% endblock %}
{% block scripts %}
<script>
  document.addEventListener('DOMContentLoaded', function() {
    submitAgent('perfForm','perfResult','perfLoader','/api/performance');
    document.getElementById('perfForm').addEventListener('submit', function(){
      document.getElementById('perfPlaceholder').style.display='none';
    });
  });
</script>
{% endblock %}"""


# =============================================================================
# PAGE: TRAINING ADVISOR
# =============================================================================

TRAINING_HTML = """{% extends 'base' %}
{% block title %}Training Advisor – AthleteIQ AI{% endblock %}
{% block topbar_title %}<i class="bi bi-lightning-charge me-2"></i>Training Advisor{% endblock %}
{% block content %}

<div class="row g-4">
  <div class="col-lg-5">
    <div class="card-ai">
      <div class="section-title"><i class="bi bi-lightning-charge me-1"></i>Personalised Training Plan</div>
      <p style="font-size:.82rem;color:var(--muted);margin-bottom:18px;">
        Agent 3 generates AI-powered personalised training recommendations, weekly plans,
        and recovery strategies using IBM Granite.
      </p>
      <form id="trainForm">
        <div class="mb-3">
          <label class="form-label">Athlete Name</label>
          <input name="athlete_name" class="form-control" placeholder="e.g. James Okafor"/>
        </div>
        <div class="row g-2 mb-3">
          <div class="col">
            <label class="form-label">Sport</label>
            <select name="sport" class="form-select">
              <option value="">Select Sport</option>
              <option>Football</option><option>Athletics</option>
              <option>Basketball</option><option>Swimming</option>
              <option>Tennis</option><option>Rugby</option>
              <option>Cricket</option><option>Cycling</option>
            </select>
          </div>
          <div class="col">
            <label class="form-label">Fitness Level</label>
            <select name="fitness_level" class="form-select">
              <option value="intermediate">Intermediate</option>
              <option value="beginner">Beginner</option>
              <option value="advanced">Advanced</option>
              <option value="elite">Elite</option>
            </select>
          </div>
        </div>
        <div class="mb-3">
          <label class="form-label">Performance Goals</label>
          <input name="goals" class="form-control"
            placeholder="e.g. Improve sprint speed and reduce injury risk"/>
        </div>
        <div class="row g-2 mb-3">
          <div class="col">
            <label class="form-label">Training Days / Week</label>
            <select name="training_days" class="form-select">
              <option value="3">3 days</option>
              <option value="4">4 days</option>
              <option value="5" selected>5 days</option>
              <option value="6">6 days</option>
            </select>
          </div>
          <div class="col">
            <label class="form-label">Competition Date</label>
            <input name="competition_date" class="form-control" type="date"/>
          </div>
        </div>
        <div class="mb-4">
          <label class="form-label">Focus Areas</label>
          <textarea name="focus_areas" class="form-control" rows="2"
            placeholder="e.g. Agility, recovery, upper body strength, cardio endurance"></textarea>
        </div>
        <button type="submit" class="btn btn-primary-ai w-100">
          <i class="bi bi-cpu me-2"></i>Generate Plan with IBM Granite
        </button>
      </form>
      <div id="trainLoader" class="loading-overlay mt-3">
        <div class="spinner-border spinner-border-sm" style="color:var(--secondary);"></div>
        <span>Generating personalised training plan…</span>
      </div>
    </div>
  </div>

  <div class="col-lg-7">
    <!-- Training components -->
    <div class="section-title"><i class="bi bi-calendar3 me-1"></i>Training Components</div>
    <div class="row g-3 mb-3">
      {% for component, icon, color, desc in [
        ('Strength & Conditioning','bi-dumbbell','secondary','Progressive overload, functional strength, core stability'),
        ('Endurance Training','bi-heart-pulse','success','Zone 2 cardio, VO2 max intervals, lactate threshold work'),
        ('Agility & Speed','bi-arrow-right-circle','accent','SAQ drills, sprint mechanics, reactive agility circuits'),
        ('Recovery Protocol','bi-moon-stars','purple','Mobility, sleep optimisation, nutrition, active recovery')
      ] %}
      <div class="col-md-6">
        <div class="card-ai" style="padding:16px;display:flex;gap:12px;align-items:flex-start;">
          <div style="width:38px;height:38px;border-radius:8px;background:rgba(0,180,216,.1);color:var(--{{ color }});display:flex;align-items:center;justify-content:center;font-size:18px;flex-shrink:0;">
            <i class="bi {{ icon }}"></i>
          </div>
          <div>
            <div style="font-size:.84rem;font-weight:600;color:#e8edf5;margin-bottom:3px;">{{ component }}</div>
            <div style="font-size:.75rem;color:var(--muted);line-height:1.5;">{{ desc }}</div>
          </div>
        </div>
      </div>
      {% endfor %}
    </div>

    <!-- Sample weekly schedule -->
    <div class="card-ai mb-3">
      <div class="section-title" style="font-size:.82rem;"><i class="bi bi-calendar-week me-1"></i>Sample Weekly Structure</div>
      <div style="display:grid;grid-template-columns:repeat(7,1fr);gap:6px;">
        {% for day, label, color in [
          ('Mon','Strength','secondary'),('Tue','Speed','accent'),
          ('Wed','Endurance','success'),('Thu','Agility','purple'),
          ('Fri','Technical','secondary'),('Sat','Match/Test','accent'),
          ('Sun','Recovery','muted')
        ] %}
        <div style="background:#0a1220;border:1px solid #1e3050;border-radius:8px;padding:8px 4px;text-align:center;">
          <div style="font-size:.68rem;color:var(--muted);margin-bottom:3px;">{{ day }}</div>
          <div style="font-size:.72rem;font-weight:600;color:var(--{{ color }});">{{ label }}</div>
        </div>
        {% endfor %}
      </div>
    </div>

    <!-- AI Response -->
    <div id="trainResult" class="response-box">
      <div class="response-header"></div>
      <pre class="response-body" style="white-space:pre-wrap;font-family:inherit;margin:0;"></pre>
    </div>
    <div class="card-ai" id="trainPlaceholder">
      <div class="chart-placeholder">
        <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/>
        </svg>
        <span>Fill in the athlete profile to receive an AI-generated training plan</span>
      </div>
    </div>
  </div>
</div>

{% endblock %}
{% block scripts %}
<script>
  document.addEventListener('DOMContentLoaded', function() {
    submitAgent('trainForm','trainResult','trainLoader','/api/training');
    document.getElementById('trainForm').addEventListener('submit', function(){
      document.getElementById('trainPlaceholder').style.display='none';
    });
  });
</script>
{% endblock %}"""


# =============================================================================
# PAGE: COACHING DASHBOARD
# =============================================================================

COACHING_HTML = """{% extends 'base' %}
{% block title %}Coaching Dashboard – AthleteIQ AI{% endblock %}
{% block topbar_title %}<i class="bi bi-trophy me-2"></i>Coaching Dashboard{% endblock %}
{% block content %}

<!-- Dashboard Metrics -->
<div class="row g-3 mb-4">
  {% for label, val, icon, color, sub in [
    ('Squad Size','4','people','secondary','Active athletes'),
    ('Avg Performance','79/100','graph-up','success','+5.2% this season'),
    ('Training Sessions','404','lightning','accent','Logged this season'),
    ('Injury Days','21','bandaid','danger','Across squad')
  ] %}
  <div class="col-6 col-md-3">
    <div class="metric-tile">
      <div class="metric-icon" style="background:rgba(0,180,216,.08);color:var(--{{ color }});">
        <i class="bi bi-{{ icon }}"></i>
      </div>
      <div>
        <div class="metric-value" style="color:var(--{{ color }});font-size:1.4rem;">{{ val }}</div>
        <div class="metric-label">{{ label }}</div>
        <div style="font-size:.7rem;color:var(--muted);">{{ sub }}</div>
      </div>
    </div>
  </div>
  {% endfor %}
</div>

<div class="row g-4">
  <!-- Left: Coaching Report Form -->
  <div class="col-lg-5">
    <div class="card-ai mb-3">
      <div class="section-title"><i class="bi bi-file-earmark-text me-1"></i>Generate Coaching Report</div>
      <form id="coachForm">
        <div class="mb-3">
          <label class="form-label">Athlete / Squad</label>
          <input name="athlete_name" class="form-control" placeholder="e.g. Sofia Müller (or leave blank for squad)"/>
        </div>
        <div class="row g-2 mb-3">
          <div class="col">
            <label class="form-label">Sport</label>
            <select name="sport" class="form-select">
              <option value="">All Sports</option>
              <option>Football</option><option>Athletics</option>
              <option>Basketball</option><option>Swimming</option>
            </select>
          </div>
          <div class="col">
            <label class="form-label">Report Type</label>
            <select name="report_type" class="form-select">
              <option value="comprehensive">Comprehensive</option>
              <option value="progress">Progress Report</option>
              <option value="executive">Executive Summary</option>
              <option value="development">Development Plan</option>
            </select>
          </div>
        </div>
        <div class="row g-2 mb-3">
          <div class="col">
            <label class="form-label">Time Period</label>
            <select name="time_period" class="form-select">
              <option value="season">This Season</option>
              <option value="month">Last Month</option>
              <option value="quarter">Last Quarter</option>
              <option value="year">Full Year</option>
            </select>
          </div>
          <div class="col">
            <label class="form-label">Coaching Focus</label>
            <input name="coaching_focus" class="form-control" placeholder="e.g. Tactical awareness"/>
          </div>
        </div>
        <button type="submit" class="btn btn-primary-ai w-100">
          <i class="bi bi-cpu me-2"></i>Generate Report with IBM Granite
        </button>
      </form>
      <div id="coachLoader" class="loading-overlay mt-3">
        <div class="spinner-border spinner-border-sm" style="color:var(--secondary);"></div>
        <span>Generating coaching report…</span>
      </div>
    </div>

    <!-- Athlete Roster -->
    <div class="card-ai">
      <div class="section-title"><i class="bi bi-people me-1"></i>Athlete Roster</div>
      {% for a in athletes %}
      <div style="display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid #1a2840;" class="{% if loop.last %}border-0{% endif %}">
        <div style="width:38px;height:38px;border-radius:50%;background:linear-gradient(135deg,var(--primary),var(--secondary));display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700;color:#fff;flex-shrink:0;">
          {{ a.name[0] }}
        </div>
        <div style="flex:1;min-width:0;">
          <div style="font-size:.85rem;font-weight:600;color:#e8edf5;">{{ a.name }}</div>
          <div style="font-size:.74rem;color:var(--muted);">{{ a.sport }} · {{ a.position }}</div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:.8rem;font-weight:700;color:var(--success);">{{ a.fitness.agility_score }}/100</div>
          <div style="font-size:.68rem;color:var(--muted);">Agility</div>
        </div>
      </div>
      {% endfor %}
    </div>
  </div>

  <!-- Right: Charts + AI Response -->
  <div class="col-lg-7">
    <!-- Progress overview -->
    <div class="card-ai mb-3">
      <div class="section-title"><i class="bi bi-bar-chart-steps me-1"></i>Athlete Performance Comparison</div>
      {% for a in athletes %}
      <div class="perf-bar-wrap">
        <div class="perf-bar-label">
          <span>{{ a.name }} ({{ a.sport }})</span>
          <span>{{ ((a.fitness.strength_score + a.fitness.agility_score + a.fitness.recovery_score) // 3) }}%</span>
        </div>
        <div class="progress">
          <div class="progress-bar" style="width:{{ ((a.fitness.strength_score + a.fitness.agility_score + a.fitness.recovery_score) // 3) }}%;background:var(--secondary);"></div>
        </div>
      </div>
      {% endfor %}
    </div>

    <!-- Charts -->
    <div class="row g-3 mb-3">
      <div class="col-md-6">
        <div class="card-ai" style="padding:14px;">
          <div style="font-size:.78rem;color:var(--muted);margin-bottom:8px;"><i class="bi bi-graph-up me-1"></i>Workload Distribution</div>
          <div class="chart-placeholder" style="height:140px;">
            <svg width="100%" height="100%" viewBox="0 0 160 120">
              <rect x="10" y="80" width="20" height="30" fill="#00b4d8" rx="3"/>
              <rect x="40" y="60" width="20" height="50" fill="#00b4d8" rx="3"/>
              <rect x="70" y="40" width="20" height="70" fill="#f4a261" rx="3"/>
              <rect x="100" y="55" width="20" height="55" fill="#00b4d8" rx="3"/>
              <rect x="130" y="70" width="20" height="40" fill="#2ecc71" rx="3"/>
              <text x="15" y="120" fill="#8899aa" font-size="8">Mon</text>
              <text x="45" y="120" fill="#8899aa" font-size="8">Tue</text>
              <text x="75" y="120" fill="#8899aa" font-size="8">Wed</text>
              <text x="104" y="120" fill="#8899aa" font-size="8">Thu</text>
              <text x="134" y="120" fill="#8899aa" font-size="8">Fri</text>
            </svg>
          </div>
        </div>
      </div>
      <div class="col-md-6">
        <div class="card-ai" style="padding:14px;">
          <div style="font-size:.78rem;color:var(--muted);margin-bottom:8px;"><i class="bi bi-pie-chart me-1"></i>Goal Achievement</div>
          <div class="chart-placeholder" style="height:140px;">
            <svg width="100%" height="100%" viewBox="0 0 160 130">
              <!-- Donut chart approximation -->
              <circle cx="80" cy="65" r="45" fill="none" stroke="#1e3050" stroke-width="18"/>
              <circle cx="80" cy="65" r="45" fill="none" stroke="#00b4d8" stroke-width="18"
                stroke-dasharray="180 102" stroke-linecap="round"
                transform="rotate(-90 80 65)"/>
              <circle cx="80" cy="65" r="45" fill="none" stroke="#2ecc71" stroke-width="18"
                stroke-dasharray="60 222" stroke-linecap="round"
                transform="rotate(86 80 65)"/>
              <circle cx="80" cy="65" r="45" fill="none" stroke="#f39c12" stroke-width="18"
                stroke-dasharray="42 240" stroke-linecap="round"
                transform="rotate(203 80 65)"/>
              <text x="68" y="60" fill="#e8edf5" font-size="14" font-weight="bold">79%</text>
              <text x="58" y="76" fill="#8899aa" font-size="9">Goals Met</text>
            </svg>
          </div>
        </div>
      </div>
    </div>

    <!-- AI Response -->
    <div id="coachResult" class="response-box">
      <div class="response-header"></div>
      <pre class="response-body" style="white-space:pre-wrap;font-family:inherit;margin:0;"></pre>
    </div>
    <div class="card-ai" id="coachPlaceholder">
      <div class="chart-placeholder">
        <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
          <polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/>
          <line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/>
        </svg>
        <span>Generate a coaching report to view AI-powered insights</span>
      </div>
    </div>
  </div>
</div>

{% endblock %}
{% block scripts %}
<script>
  document.addEventListener('DOMContentLoaded', function() {
    submitAgent('coachForm','coachResult','coachLoader','/api/coaching');
    document.getElementById('coachForm').addEventListener('submit', function(){
      document.getElementById('coachPlaceholder').style.display='none';
    });
  });
</script>
{% endblock %}"""


# =============================================================================
# PAGE: ABOUT
# =============================================================================

ABOUT_HTML = """{% extends 'base' %}
{% block title %}About – AthleteIQ AI{% endblock %}
{% block topbar_title %}<i class="bi bi-info-circle me-2"></i>About AthleteIQ AI{% endblock %}
{% block content %}

<div class="row g-4">
  <div class="col-lg-8">

    <!-- Overview -->
    <div class="card-ai mb-4">
      <div class="section-title"><i class="bi bi-stars me-1"></i>Platform Overview</div>
      <p style="font-size:.88rem;color:#aabbd0;line-height:1.8;">
        <strong style="color:#e8edf5;">AthleteIQ AI</strong> is an agentic AI-powered athlete performance
        analysis platform built on IBM watsonx.ai Granite Models. It combines Retrieval-Augmented Generation
        (RAG), multi-agent orchestration, and large language model reasoning to provide coaches, athletes,
        sports scientists, and performance analysts with intelligent, explainable insights.
      </p>
    </div>

    <!-- Four Agent Architecture -->
    <div class="card-ai mb-4">
      <div class="section-title"><i class="bi bi-diagram-3 me-1"></i>Four-Agent Architecture</div>
      {% for num, name, icon, color, desc in [
        (1,'Athlete Data Retrieval Agent','person-lines-fill','secondary',
         'Uses Retrieval-Augmented Generation (RAG) to retrieve athlete records, match statistics, fitness assessments, and training logs from structured data stores. Retrieved context is passed to IBM Granite for intelligent summarisation.'),
        (2,'Performance Analysis Agent','graph-up-arrow','success',
         'Analyses performance metrics to identify trends, strengths, weaknesses, and improvement opportunities. Generates performance scores, consistency ratings, and comparative athlete evaluations using IBM Granite reasoning.'),
        (3,'Training Recommendation Agent','lightning-charge','accent',
         'Generates personalised weekly training plans, strength and conditioning programmes, endurance protocols, agility drills, recovery strategies, and injury prevention recommendations based on athlete data.'),
        (4,'Coaching Insight Agent','trophy','purple',
         'Produces executive coaching reports, progress summaries, goal achievement status, athlete comparison analyses, and long-term development roadmaps in a professional format suitable for coaching and management staff.')
      ] %}
      <div class="timeline-item">
        <div class="timeline-dot" style="background:rgba(0,180,216,.1);color:var(--{{ color }});">
          <i class="bi bi-{{ icon }}"></i>
        </div>
        <div>
          <div style="font-weight:700;font-size:.9rem;color:#e8edf5;margin-bottom:4px;">
            Agent {{ num }}: {{ name }}
          </div>
          <div style="font-size:.82rem;color:var(--muted);line-height:1.7;">{{ desc }}</div>
        </div>
      </div>
      {% endfor %}
    </div>

    <!-- RAG Workflow -->
    <div class="card-ai mb-4">
      <div class="section-title"><i class="bi bi-database me-1"></i>RAG Workflow</div>
      <div class="row g-3">
        {% for step, title, desc in [
          ('1','Query Input','User provides athlete name, sport, team, or performance query.'),
          ('2','Document Retrieval','Relevant athlete records are retrieved from the knowledge base using similarity matching.'),
          ('3','Context Augmentation','Retrieved data is injected into the IBM Granite prompt as structured context.'),
          ('4','AI Generation','IBM Granite generates an intelligent, data-grounded response.'),
          ('5','Output Delivery','The analysis, report, or recommendation is returned to the user interface.')
        ] %}
        <div class="col-md-6">
          <div style="display:flex;gap:12px;align-items:flex-start;">
            <div style="width:28px;height:28px;border-radius:50%;background:var(--primary);color:#fff;display:flex;align-items:center;justify-content:center;font-size:.75rem;font-weight:700;flex-shrink:0;">
              {{ step }}
            </div>
            <div>
              <div style="font-size:.84rem;font-weight:600;color:#e8edf5;margin-bottom:3px;">{{ title }}</div>
              <div style="font-size:.78rem;color:var(--muted);line-height:1.5;">{{ desc }}</div>
            </div>
          </div>
        </div>
        {% endfor %}
      </div>
    </div>

  </div>

  <div class="col-lg-4">

    <!-- IBM watsonx.ai -->
    <div class="card-ai mb-3">
      <div class="section-title"><i class="bi bi-cpu me-1"></i>IBM watsonx.ai</div>
      <div style="font-size:.82rem;color:var(--muted);line-height:1.7;">
        IBM watsonx.ai is an enterprise AI and data platform designed for AI model training,
        deployment, and governance. AthleteIQ AI uses the Granite model family — IBM's
        purpose-built foundation models — for secure, enterprise-grade language generation.
      </div>
      <div class="mt-3">
        {% for label, val in [('Model','granite-3-1-8b-base'),('Provider','IBM watsonx.ai'),('Decoding','Greedy'),('Max Tokens','900')] %}
        <div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #1e3050;font-size:.78rem;">
          <span style="color:var(--muted);">{{ label }}</span>
          <span style="color:var(--secondary);font-weight:600;">{{ val }}</span>
        </div>
        {% endfor %}
      </div>
    </div>

    <!-- Tech Stack -->
    <div class="card-ai mb-3">
      <div class="section-title"><i class="bi bi-stack me-1"></i>Technology Stack</div>
      {% for tech, desc in [
        ('Python 3.x','Backend language'),
        ('Flask','Web framework'),
        ('IBM watsonx.ai','LLM AI engine'),
        ('Granite Models','Foundation models'),
        ('Bootstrap 5','Frontend UI'),
        ('RAG Architecture','Knowledge retrieval'),
        ('Multi-Agent AI','Orchestration layer')
      ] %}
      <div style="display:flex;align-items:center;justify-content:space-between;padding:6px 0;border-bottom:1px solid #1a2840;font-size:.8rem;">
        <span style="color:#e8edf5;font-weight:600;">{{ tech }}</span>
        <span style="color:var(--muted);">{{ desc }}</span>
      </div>
      {% endfor %}
    </div>

    <!-- Use Cases -->
    <div class="card-ai">
      <div class="section-title"><i class="bi bi-trophy me-1"></i>Ideal For</div>
      <div style="display:flex;flex-direction:column;gap:6px;">
        {% for use in [
          'IBM Hackathons & SkillsBuild Showcases',
          'Sports Analytics Conferences',
          'College & University Demonstrations',
          'Athlete Development Workshops',
          'AI in Sports Events',
          'Performance Coaching Seminars',
          'Portfolio & Capstone Projects'
        ] %}
        <div style="display:flex;align-items:center;gap:8px;font-size:.8rem;color:#aabbd0;">
          <i class="bi bi-check-circle-fill" style="color:var(--success);font-size:.75rem;"></i>
          {{ use }}
        </div>
        {% endfor %}
      </div>
    </div>

  </div>
</div>

{% endblock %}"""


# =============================================================================
# PAGE: API STATUS DASHBOARD
# =============================================================================

STATUS_HTML = """{% extends 'base' %}
{% block title %}API Status – AthleteIQ AI{% endblock %}
{% block topbar_title %}<i class="bi bi-heart-pulse me-2"></i>API Status Dashboard{% endblock %}
{% block content %}

<!-- Live status banner -->
<div id="statusBanner" class="mb-4" style="background:linear-gradient(135deg,#0a1628,#0f4c81);border:1px solid #1e3050;border-radius:14px;padding:24px 28px;display:flex;align-items:center;gap:18px;">
  <div id="statusDot" style="width:18px;height:18px;border-radius:50%;background:var(--warning);flex-shrink:0;animation:pulse 1.5s infinite;"></div>
  <div>
    <div id="statusText" style="font-size:1.1rem;font-weight:700;color:#fff;">Checking system status…</div>
    <div id="statusSub" style="font-size:.8rem;color:#aabbd0;margin-top:3px;">Connecting to IBM watsonx.ai</div>
  </div>
  <div style="margin-left:auto;text-align:right;">
    <div style="font-size:.75rem;color:var(--muted);">Last checked</div>
    <div id="lastChecked" style="font-size:.82rem;color:var(--secondary);font-weight:600;">—</div>
  </div>
</div>
<style>
@keyframes pulse {
  0%,100%{opacity:1;transform:scale(1);}
  50%{opacity:.6;transform:scale(1.25);}
}
</style>

<!-- Credential & Config cards -->
<div class="row g-3 mb-4">
  <div class="col-md-4">
    <div class="metric-tile">
      <div class="metric-icon" style="background:rgba(0,180,216,.1);color:var(--secondary);">
        <i class="bi bi-key"></i>
      </div>
      <div>
        <div class="metric-label">API Key</div>
        <div id="apiKeyStatus" class="metric-value" style="font-size:1.1rem;">—</div>
      </div>
    </div>
  </div>
  <div class="col-md-4">
    <div class="metric-tile">
      <div class="metric-icon" style="background:rgba(46,204,113,.1);color:var(--success);">
        <i class="bi bi-folder2"></i>
      </div>
      <div>
        <div class="metric-label">Project ID</div>
        <div id="projectIdStatus" class="metric-value" style="font-size:1.1rem;">—</div>
      </div>
    </div>
  </div>
  <div class="col-md-4">
    <div class="metric-tile">
      <div class="metric-icon" style="background:rgba(244,162,97,.1);color:var(--accent);">
        <i class="bi bi-globe"></i>
      </div>
      <div>
        <div class="metric-label">Endpoint URL</div>
        <div id="endpointStatus" class="metric-value" style="font-size:.82rem;font-weight:600;">—</div>
      </div>
    </div>
  </div>
</div>

<div class="row g-4">
  <!-- Left: System Details -->
  <div class="col-lg-6">
    <div class="card-ai mb-3">
      <div class="section-title"><i class="bi bi-cpu me-1"></i>Model Configuration</div>
      <table style="width:100%;border-collapse:collapse;font-size:.83rem;">
        {% for label, val in [
          ('Model ID','ibm/granite-4-h-small'),
          ('Model Family','IBM Granite 4'),
          ('API Version','Chat Completion (/ml/v1/text/chat)'),
          ('Max Tokens','900'),
          ('Temperature','0.3'),
          ('RAG Enabled','Yes – DictLoader Knowledge Base'),
        ] %}
        <tr style="border-bottom:1px solid #1e3050;">
          <td style="padding:9px 4px;color:var(--muted);width:46%;">{{ label }}</td>
          <td style="padding:9px 4px;color:var(--secondary);font-weight:600;">{{ val }}</td>
        </tr>
        {% endfor %}
      </table>
    </div>

    <div class="card-ai">
      <div class="section-title"><i class="bi bi-diagram-3 me-1"></i>Agent Registry</div>
      {% for num, name, route, badge, color in [
        (1,'Athlete Data Retrieval Agent','/athlete-data','RAG','secondary'),
        (2,'Performance Analysis Agent','/performance','Trend AI','success'),
        (3,'Training Recommendation Agent','/training','Planning','accent'),
        (4,'Coaching Insight Agent','/coaching','Reports','purple'),
      ] %}
      <div style="display:flex;align-items:center;gap:12px;padding:9px 0;border-bottom:1px solid #1a2840;" class="{% if loop.last %}border-0{% endif %}">
        <div style="width:28px;height:28px;border-radius:50%;background:var(--primary);color:#fff;display:flex;align-items:center;justify-content:center;font-size:.75rem;font-weight:700;flex-shrink:0;">{{ num }}</div>
        <div style="flex:1;">
          <div style="font-size:.83rem;font-weight:600;color:#e8edf5;">{{ name }}</div>
          <div style="font-size:.74rem;color:var(--muted);">{{ route }}</div>
        </div>
        <span style="background:rgba(0,180,216,.12);color:var(--{{ color }});border:1px solid rgba(0,180,216,.25);border-radius:20px;font-size:.68rem;font-weight:600;padding:2px 9px;">{{ badge }}</span>
        <span id="agent{{ num }}dot" style="width:8px;height:8px;border-radius:50%;background:var(--warning);flex-shrink:0;"></span>
      </div>
      {% endfor %}
    </div>
  </div>

  <!-- Right: Raw JSON + Connectivity test -->
  <div class="col-lg-6">
    <div class="card-ai mb-3">
      <div class="section-title"><i class="bi bi-broadcast me-1"></i>Live Connectivity</div>
      <p style="font-size:.8rem;color:var(--muted);margin-bottom:14px;">
        Sends a real request to IBM watsonx.ai and measures round-trip latency.
      </p>
      <button id="pingBtn" class="btn btn-primary-ai w-100 mb-3" onclick="runPing()">
        <i class="bi bi-wifi me-2"></i>Test IBM Granite Connection
      </button>
      <div id="pingLoader" class="loading-overlay" style="display:none;justify-content:center;">
        <div class="spinner-border spinner-border-sm" style="color:var(--secondary);"></div>
        <span style="margin-left:8px;font-size:.83rem;color:var(--secondary);">Calling IBM Granite 4…</span>
      </div>
      <div id="pingResult" style="display:none;">
        <div style="display:flex;justify-content:space-between;font-size:.78rem;margin-bottom:8px;">
          <span style="color:var(--muted);">Status</span>
          <span id="pingStatus" style="font-weight:700;"></span>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:.78rem;margin-bottom:8px;">
          <span style="color:var(--muted);">Latency</span>
          <span id="pingLatency" style="color:var(--secondary);font-weight:600;"></span>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:.78rem;margin-bottom:12px;">
          <span style="color:var(--muted);">Model Response</span>
          <span></span>
        </div>
        <div id="pingResponse" class="response-box visible" style="max-height:140px;font-size:.78rem;padding:12px 14px;"></div>
      </div>
    </div>

    <div class="card-ai">
      <div class="section-title"><i class="bi bi-code-slash me-1"></i>Raw API JSON</div>
      <p style="font-size:.78rem;color:var(--muted);margin-bottom:10px;">
        Live response from <code style="color:var(--secondary);">/api/status</code>
      </p>
      <pre id="rawJson" class="response-box visible" style="max-height:240px;font-size:.74rem;padding:14px;"></pre>
      <button onclick="loadStatus()" class="btn btn-outline-ai btn-sm mt-2 w-100">
        <i class="bi bi-arrow-clockwise me-1"></i>Refresh
      </button>
    </div>
  </div>
</div>

{% endblock %}
{% block scripts %}
<script>
  async function loadStatus() {
    try {
      const r = await fetch('/api/status');
      const j = await r.json();

      // Raw JSON panel
      document.getElementById('rawJson').textContent = JSON.stringify(j, null, 2);

      // Credential tiles
      document.getElementById('apiKeyStatus').innerHTML = j.api_key_configured
        ? '<span style="color:var(--success);">Configured</span>'
        : '<span style="color:var(--danger);">Missing</span>';
      document.getElementById('projectIdStatus').innerHTML = j.project_id_configured
        ? '<span style="color:var(--success);">Configured</span>'
        : '<span style="color:var(--danger);">Missing</span>';
      document.getElementById('endpointStatus').innerHTML =
        '<span style="color:var(--secondary);">' + (j.watsonx_url || '—') + '</span>';

      // Status banner
      const allOk = j.api_key_configured && j.project_id_configured;
      const dot  = document.getElementById('statusDot');
      const txt  = document.getElementById('statusText');
      const sub  = document.getElementById('statusSub');
      if (allOk) {
        dot.style.background  = 'var(--success)';
        dot.style.animation   = 'none';
        txt.textContent = 'All Systems Operational';
        sub.textContent = 'IBM watsonx.ai credentials configured · Granite 4 ready';
      } else {
        dot.style.background = 'var(--danger)';
        txt.textContent = 'Configuration Issue Detected';
        sub.textContent = 'Check your .env file for missing credentials';
      }
      document.getElementById('lastChecked').textContent =
        new Date().toLocaleTimeString();

      // Agent dots → green
      [1,2,3,4].forEach(n => {
        const d = document.getElementById('agent' + n + 'dot');
        if (d) { d.style.background = allOk ? 'var(--success)' : 'var(--danger)'; }
      });
    } catch(e) {
      document.getElementById('rawJson').textContent = 'Error: ' + e.message;
    }
  }

  async function runPing() {
    const btn    = document.getElementById('pingBtn');
    const loader = document.getElementById('pingLoader');
    const result = document.getElementById('pingResult');
    btn.disabled = true;
    loader.style.display = 'flex';
    result.style.display = 'none';

    const t0 = Date.now();
    try {
      const r  = await fetch('/api/ping', { method: 'POST' });
      const j  = await r.json();
      const ms = Date.now() - t0;

      document.getElementById('pingStatus').innerHTML = j.ok
        ? '<span style="color:var(--success);">Connected</span>'
        : '<span style="color:var(--danger);">Failed</span>';
      document.getElementById('pingLatency').textContent = ms + ' ms';
      document.getElementById('pingResponse').textContent = j.response || j.error || '—';
      result.style.display = 'block';
    } catch(e) {
      document.getElementById('pingStatus').innerHTML = '<span style="color:var(--danger);">Error</span>';
      document.getElementById('pingLatency').textContent = (Date.now() - t0) + ' ms';
      document.getElementById('pingResponse').textContent = e.message;
      result.style.display = 'block';
    } finally {
      loader.style.display = 'none';
      btn.disabled = false;
    }
  }

  document.addEventListener('DOMContentLoaded', loadStatus);
</script>
{% endblock %}"""


# =============================================================================
# FLASK ROUTES
# =============================================================================

def render_page(template_str: str, active: str, **kwargs):
    """Render a page template that extends 'base'.
    Uses a Jinja2 DictLoader so {% extends 'base' %} resolves to BASE_HTML.
    """
    env = Environment(
        loader=DictLoader({"base": BASE_HTML, "page": template_str}),
        autoescape=False,
    )
    tmpl = env.get_template("page")
    return tmpl.render(
        active=active,
        year=datetime.datetime.now().year,
        athletes=ATHLETE_KNOWLEDGE_BASE,
        **kwargs
    )


@app.route("/")
def home():
    return render_page(HOME_HTML, active="home")


@app.route("/athlete-data")
def athlete_data_page():
    return render_page(ATHLETE_DATA_HTML, active="athlete_data")


@app.route("/performance")
def performance_page():
    return render_page(PERFORMANCE_HTML, active="performance")


@app.route("/training")
def training_page():
    return render_page(TRAINING_HTML, active="training")


@app.route("/coaching")
def coaching_page():
    return render_page(COACHING_HTML, active="coaching")


@app.route("/about")
def about_page():
    return render_page(ABOUT_HTML, active="about")


@app.route("/status")
def status_page():
    """Styled API Status Dashboard page."""
    return render_page(STATUS_HTML, active="status")


# =============================================================================
# API ENDPOINTS – Agent Orchestrator Routes
# =============================================================================

@app.route("/api/athlete-data", methods=["POST"])
def api_athlete_data():
    """API endpoint → Athlete Data Retrieval Agent (RAG)."""
    result = orchestrator(
        "athlete_data",
        athlete_name=request.form.get("athlete_name", ""),
        sport=request.form.get("sport", ""),
        team=request.form.get("team", ""),
        position=request.form.get("position", ""),
        season=request.form.get("season", ""),
        query=request.form.get("query", ""),
    )
    return jsonify(result)


@app.route("/api/performance", methods=["POST"])
def api_performance():
    """API endpoint → Performance Analysis Agent."""
    result = orchestrator(
        "performance",
        athlete_name=request.form.get("athlete_name", ""),
        sport=request.form.get("sport", ""),
        analysis_type=request.form.get("analysis_type", "comprehensive"),
        compare_athlete=request.form.get("compare_athlete", ""),
        metrics_focus=request.form.get("metrics_focus", ""),
    )
    return jsonify(result)


@app.route("/api/training", methods=["POST"])
def api_training():
    """API endpoint → Training Recommendation Agent."""
    result = orchestrator(
        "training",
        athlete_name=request.form.get("athlete_name", ""),
        sport=request.form.get("sport", ""),
        fitness_level=request.form.get("fitness_level", "intermediate"),
        goals=request.form.get("goals", ""),
        training_days=int(request.form.get("training_days", 5)),
        competition_date=request.form.get("competition_date", ""),
        focus_areas=request.form.get("focus_areas", ""),
    )
    return jsonify(result)


@app.route("/api/coaching", methods=["POST"])
def api_coaching():
    """API endpoint → Coaching Insight Agent."""
    result = orchestrator(
        "coaching_insight",
        athlete_name=request.form.get("athlete_name", ""),
        sport=request.form.get("sport", ""),
        report_type=request.form.get("report_type", "comprehensive"),
        time_period=request.form.get("time_period", "season"),
        coaching_focus=request.form.get("coaching_focus", ""),
    )
    return jsonify(result)


@app.route("/api/status")
def api_status():
    """JSON health-check endpoint — consumed by the /status page via fetch()."""
    return jsonify({
        "status":               "online",
        "application":          "AthleteIQ AI",
        "version":              "2.0.0",
        "model":                GRANITE_MODEL_ID,
        "model_api":            "Chat Completion (/ml/v1/text/chat)",
        "agents":               ["athlete_data", "performance", "training", "coaching_insight"],
        "rag_enabled":          True,
        "watsonx_url":          WATSONX_URL,
        "project_id_configured": bool(WATSONX_PROJECT_ID),
        "api_key_configured":   bool(WATSONX_API_KEY),
        "timestamp":            datetime.datetime.now().isoformat(),
    })


@app.route("/api/ping", methods=["POST"])
def api_ping():
    """Live connectivity test — calls IBM Granite with a tiny prompt and returns latency."""
    try:
        response_text = generate_response(
            "Reply with exactly three words: System is operational."
        )
        ok = "error" not in response_text.lower()[:20]
        return jsonify({"ok": ok, "response": response_text[:200]})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 200


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import threading, webbrowser, socket

    # ── Find a free port automatically ───────────────────────────────────────
    def find_free_port(preferred=5001):
        for port in range(preferred, preferred + 20):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", port))
                    return port
                except OSError:
                    continue
        return preferred

    PORT = find_free_port(5001)

    print("=" * 60)
    print("  AthleteIQ AI - Intelligent Performance Analysis Assistant")
    print("  Powered by IBM watsonx.ai Granite 4")
    print("=" * 60)
    print(f"  WATSONX_URL        : {WATSONX_URL}")
    print(f"  API Key configured : {'YES' if WATSONX_API_KEY else 'NO'}")
    print(f"  Project ID set     : {'YES' if WATSONX_PROJECT_ID else 'NO'}")
    print(f"  Port               : {PORT}")
    print("=" * 60)
    print(f"  Opening browser -> http://127.0.0.1:{PORT}")
    print("  Press Ctrl+C to stop")
    print("=" * 60)

    # ── Open browser automatically after 1.5 s ────────────────────────────────
    def open_browser():
        import time
        time.sleep(1.5)
        webbrowser.open(f"http://127.0.0.1:{PORT}")

    threading.Thread(target=open_browser, daemon=True).start()

    # ── Start Flask (use_reloader=False prevents double-launch) ──────────────
    app.run(debug=False, host="127.0.0.1", port=PORT, use_reloader=False)
