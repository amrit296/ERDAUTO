import os, sys, re, json, argparse, csv, requests
sys.stdout.reconfigure(encoding='utf-8')
import sqlite3
# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

OLLAMA_URL   = "http://localhost:11434/api/chat"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:3b")
TIMEOUT      = 1800

MEDALLION = {
    "bronze": {"label": "Bronze (Raw)",      "color": "#bf6a00"},
    "silver": {"label": "Silver (Cleansed)", "color": "#9c27b0"},
    "gold":   {"label": "Gold (Curated)",    "color": "#e6a817"},
}

# ─────────────────────────────────────────────────────────────────────────────
#  ENV + LLM BACKEND  (ollama | gemini — set AI_PROVIDER in .env)
# ─────────────────────────────────────────────────────────────────────────────

def load_env():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if not os.path.exists(p):
        return
    with open(p, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ[k.strip()] = v.strip().strip('"').strip("'")

def call_llm(system: str, user: str, label: str) -> str:
    provider = os.environ.get("AI_PROVIDER", "ollama").lower()
    print(f"    · {label} ...", end=" ", flush=True)

    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "")
        # Model string corrected. 404 often happens if 'models/' is missing or string is exact.
        model = "gemini-3.1-flash-lite" 
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        
        try:
            r = requests.post(url, json={
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}]
            }, timeout=30)
            r.raise_for_status()
            res = r.json()
            out = res['candidates'][0]['content']['parts'][0]['text']
            print("done")
            return out
        except Exception as e:
            print(f"FAIL (Gemini: {e})")
            return "{}" # Return empty JSON to prevent script crash
    else:
        # Fallback to local Ollama if Gemini fails or is selected
        try:
            r = requests.post("http://localhost:11434/api/chat", json={
                "model": "qwen2.5-coder:3b",
                "messages": [{"role":"system","content":system},{"role":"user","content":user}],
                "stream": False
            }, timeout=60)
            return r.json().get("message", {}).get("content", "")
        except: return "{}"
# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def strip_think(t: str) -> str:
    return re.sub(r'<think>.*?</think>', '', t, flags=re.DOTALL).strip()

def to_json(raw: str):
    t = strip_think(raw).strip()
    t = re.sub(r'^```json\s*', '', t, flags=re.IGNORECASE)
    t = re.sub(r'^```\s*',     '', t)
    t = re.sub(r'\s*```$',     '', t).strip()
    try:
        return json.loads(t)
    except Exception:
        m = re.search(r'[\[\{].*[\]\}]', t, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None

def slugify(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


PARSE_SYS = """You are a senior requirements analyst.
Read the interview transcript carefully and extract everything mentioned.
Do NOT invent anything not stated or clearly implied.

Return ONLY valid JSON, no markdown:
{
  "business_name": "short system name inferred from context",
  "raw_summary":   "2-3 sentences describing what this business does",
  "entities": [
    {
      "name":        "entity name in singular snake_case",
      "type":        "master | transaction | lookup | event | report",
      "description": "what this entity represents",
      "attributes":  ["field or attribute names explicitly mentioned"],
      "related_to":  ["other entity names mentioned in relation to this one"]
    }
  ],
  "processes":  [{"name": "", "description": "", "actors": [], "inputs": [], "outputs": []}],
  "pain_points": [],
  "goals":       [],
  "kpis":        [],
  "systems":     [{"name": "", "type": "ERP|CRM|API|File|DB|Manual", "description": ""}],
  "actors":      [],
  "regulatory":  []
}"""

def parse_interview(text: str) -> dict:
    print("\n  [PARSE] Reading interview transcript")
    raw = call_llm(PARSE_SYS, f"INTERVIEW:\n\n{text}", "entity & process extraction")
    out = to_json(raw)
    if not out or not isinstance(out, dict):
        print("  [WARN] Parse fallback — empty scaffold used")
        out = {
            "business_name": "system", "raw_summary": "",
            "entities": [], "processes": [], "pain_points": [],
            "goals": [], "kpis": [], "systems": [], "actors": [], "regulatory": []
        }
    print(f"         → {len(out.get('entities',[]))} entities  "
          f"{len(out.get('processes',[]))} processes  "
          f"{len(out.get('systems',[]))} source systems")
    print(f"         → {out.get('raw_summary','')[:110]}...")
    return out

# ─────────────────────────────────────────────────────────────────────────────
#  LAYER 1 — VALUE DRIVERS  (Why)
# ─────────────────────────────────────────────────────────────────────────────

L1_SYS = """You are an enterprise business analyst.
Given a parsed interview, derive the strategic value drivers for this system.
Ground every answer only in what was stated or clearly implied in the interview.

Return ONLY valid JSON, no markdown:
{
  "business_name":   "",
  "strategic_goals": [],
  "kpis":            [],
  "pain_points":     [],
  "stakeholders":    [],
  "regulatory":      []
}"""

def run_layer1(parsed: dict) -> dict:
    print("\n  [L1] Value Drivers — Why does this system exist?")
    raw = call_llm(L1_SYS, json.dumps(parsed), "value driver extraction")
    out = to_json(raw)
    if not out or not isinstance(out, dict):
        out = {
            "business_name":   parsed.get("business_name", "system"),
            "strategic_goals": parsed.get("goals", []),
            "kpis":            parsed.get("kpis", []),
            "pain_points":     parsed.get("pain_points", []),
            "stakeholders":    parsed.get("actors", []),
            "regulatory":      parsed.get("regulatory", [])
        }
    print(f"         → {len(out.get('strategic_goals',[]))} goals  "
          f"{len(out.get('kpis',[]))} KPIs  "
          f"{len(out.get('pain_points',[]))} pain points")
    for g in out.get("strategic_goals", [])[:3]:
        print(f"           ✦ {g}")
    return out

# ─────────────────────────────────────────────────────────────────────────────
#  LAYER 2 — BUSINESS CAPABILITIES  (What)
# ─────────────────────────────────────────────────────────────────────────────

L2_SYS = """You are an enterprise architect.
Given a parsed interview and its value drivers, map all business capabilities.
Every process and entity from the interview must appear in a domain.

Return ONLY valid JSON, no markdown:
{
  "domains": [
    {
      "name":             "",
      "description":      "",
      "processes":        [],
      "events":           [],
      "actors":           [],
      "entities_covered": []
    }
  ],
  "cross_cutting": []
}"""

def run_layer2(parsed: dict, l1: dict) -> dict:
    print("\n  [L2] Business Capabilities — What does this system do?")
    raw = call_llm(
        L2_SYS,
        f"Parsed interview:\n{json.dumps(parsed)}\n\nL1:\n{json.dumps(l1)}",
        "capability mapping"
    )
    out = to_json(raw)
    if not out or not isinstance(out, dict):
        out = {"domains": [], "cross_cutting": []}
    print(f"         → {len(out.get('domains',[]))} capability domains")
    for d in out.get("domains", [])[:4]:
        print(f"           ▸ {d.get('name','')} — {d.get('description','')[:60]}")
    return out

# ─────────────────────────────────────────────────────────────────────────────
#  LAYER 3 — DATA DISTRIBUTION  (Medallion: Bronze → Silver → Gold)
# ─────────────────────────────────────────────────────────────────────────────

L3_SYS = """You are a data engineer and medallion architecture specialist.
Design the full medallion data architecture from the parsed interview.

MEDALLION LAYERS:
  BRONZE — Raw ingestion. One table per source entity. No transformation, no FK constraints.
            Prefix: raw_. Store exactly what arrives from source systems.
  SILVER — Cleansed, validated, normalised. The operational Source of Truth.
            No prefix. Full PK/FK relationships. This IS the core ERD.
  GOLD   — Aggregated, business-ready, curated for analytics and reporting.
            Dimensions: prefix dim_.  Facts: prefix fact_.  Reports: prefix rpt_.

RULES:
  - Every entity from the interview must appear in at least one layer.
  - Bronze tables map 1:1 from source system entities.
  - Silver tables are normalised and related with proper PKs and FKs.
  - Gold tables are derived from silver for analytics (star/snowflake schema).
  - All relationships between tables must be listed.

Return ONLY valid JSON, no markdown:
{
  "bronze": [
    {
      "table":       "raw_<name>",
      "source":      "source system or entity name",
      "description": "what raw data this holds",
      "key_fields":  ["fields mentioned for this entity"]
    }
  ],
  "silver": [
    {
      "table":          "<name>",
      "from_bronze":    "raw_<name>",
      "description":    "what this cleansed table represents",
      "entity_type":    "master | transaction_header | transaction_line | lookup",
      "pk":             "primary key column name e.g. customer_id",
      "fks":            [{"column": "fk_col", "references": "other_table.pk_col"}],
      "key_attributes": ["important non-key columns inferred from interview"]
    }
  ],
  "gold": [
    {
      "table":           "dim_<name> | fact_<name> | rpt_<name>",
      "gold_type":       "dimension | fact | report",
      "from_silver":     ["silver table names this is derived from"],
      "description":     "what business question this answers",
      "grain":           "one row per ...",
      "measures":        ["numeric measure columns for fact tables"],
      "dimensions_used": ["dim_ table names referenced by fact tables"]
    }
  ],
  "relationships": [
    {
      "from_table":  "",
      "to_table":    "",
      "type":        "fk | feeds | aggregates | derives",
      "join_key":    "column used to join",
      "cardinality": "1:1 | 1:N | M:N",
      "from_layer":  "bronze | silver | gold",
      "to_layer":    "bronze | silver | gold"
    }
  ]
}"""

def run_layer3(parsed: dict, l1: dict, l2: dict) -> dict:
    print("\n  [L3] Data Distribution — Medallion Architecture (Bronze → Silver → Gold)")
    raw = call_llm(
        L3_SYS,
        f"Parsed interview:\n{json.dumps(parsed)}\n\nL1:\n{json.dumps(l1)}\n\nL2:\n{json.dumps(l2)}",
        "medallion layer design"
    )
    out = to_json(raw)
    if not out or not isinstance(out, dict):
        out = {"bronze": [], "silver": [], "gold": [], "relationships": []}

    nb = len(out.get("bronze", []))
    ns = len(out.get("silver", []))
    ng = len(out.get("gold",   []))
    nr = len(out.get("relationships", []))

    print(f"Bronze:{nb} raw tables")
    for t in out.get("bronze", [])[:4]:
        print(f"{t.get('table','')} ← {t.get('source','')}")

    print(f"Silver:{ns} operational tables (core ERD)")
    for t in out.get("silver", [])[:5]:
        print(f"{t.get('table','')} [{t.get('entity_type','')}]  "
              f"pk={t.get('pk','')}  fks={len(t.get('fks',[]))}")

    print(f"Gold:{ng} curated tables")
    for t in out.get("gold", [])[:4]:
        print(f"{t.get('table','')} [{t.get('gold_type','')}]  "
              f"{t.get('description','')[:50]}")

    print(f"{nr} relationships")
    return out

# ─────────────────────────────────────────────────────────────────────────────
#  LAYER 4 — DOMAIN DATA ASSETS  (ERD → CSV, no SQL)
# ─────────────────────────────────────────────────────────────────────────────

L4_SYS = """You are an elite data modeller.
Given the full medallion architecture, generate a complete column-level ERD for every table.

For every table in bronze, silver, and gold, list ALL columns with full metadata.
Infer standard columns for each layer type:
  Bronze:              id (BIGSERIAL PK), ingested_at (TIMESTAMPTZ), source_system (VARCHAR),
                       is_processed (BOOLEAN), raw_payload (JSONB), plus entity-specific fields.
  Silver master:       <entity>_id (BIGSERIAL PK), created_at, updated_at, is_active, plus attributes.
  Silver transaction:  <entity>_id (BIGSERIAL PK), status, created_at, plus FK cols, plus attributes.
  Silver lookup:       <entity>_id (SERIAL PK), effective_from, effective_to, plus attributes.
  Gold dimension:      <dim>_key (BIGSERIAL PK), <natural_key> (UNIQUE), valid_from, valid_to,
                       is_current (BOOLEAN), plus descriptive attributes.
  Gold fact:           <fact>_id (BIGSERIAL PK), FK columns to each dim, measure columns,
                       event_date (DATE), created_at (TIMESTAMPTZ).
  Gold report:         report_id (BIGSERIAL PK), period columns, aggregated measures.

Data types must be PostgreSQL-compatible:
  BIGSERIAL, BIGINT, INT, SERIAL, SMALLINT,
  VARCHAR(n), TEXT, CHAR(n),
  NUMERIC(precision,scale), DECIMAL(p,s),
  BOOLEAN, DATE, TIMESTAMPTZ, JSONB

Constraint values:
  PK         — primary key (one per table)
  FK         — foreign key (must have a non-empty references value)
  NOT NULL   — required field
  NULLABLE   — optional field
  UNIQUE     — unique constraint
  DEFAULT <value>  — has a default
  CHECK <expr>     — has a check constraint

Return ONLY a valid JSON array, no markdown:
[
  {
    "layer":       "bronze | silver | gold",
    "table":       "exact table name",
    "column":      "column_name",
    "data_type":   "BIGSERIAL",
    "constraint":  "PK",
    "references":  "",
    "description": "what this column stores"
  }
]"""

def run_layer4(parsed: dict, l1: dict, l2: dict, l3: dict) -> list:
    print("\n  [L4] Domain Data Assets — Building full ERD (column-level)")
    n_tables = (len(l3.get("bronze",[])) +
                len(l3.get("silver",[])) +
                len(l3.get("gold",[])))
    print(f"         → Expanding {n_tables} tables into column definitions ...")

    raw = call_llm(
        L4_SYS,
        (f"Parsed interview:\n{json.dumps(parsed)}\n\n"
         f"L1:\n{json.dumps(l1)}\n\n"
         f"L2:\n{json.dumps(l2)}\n\n"
         f"L3 Medallion:\n{json.dumps(l3)}\n\n"
         "Return the complete ERD as a JSON array."),
        "ERD column generation"
    )
    rows = to_json(raw)
    if not rows or not isinstance(rows, list):
        print("  [WARN] L4 parse failed — building minimal ERD from L3 metadata")
        rows = _fallback_erd(l3)

    rows = _enrich_relationships(rows, l3)

    tables = len({r.get("table") for r in rows})
    pks    = sum(1 for r in rows if r.get("constraint","").upper() == "PK")
    fks    = sum(1 for r in rows if r.get("constraint","").upper() == "FK")
    print(f"         → {tables} tables  {len(rows)} columns  {pks} PKs  {fks} FKs")
    return rows


def _fallback_erd(l3: dict) -> list:
    rows = []

    for t in l3.get("bronze", []):
        name = t.get("table","")
        rows += [
            {"layer":"bronze","table":name,"column":"id",            "data_type":"BIGSERIAL",    "constraint":"PK",                    "references":"","description":"Surrogate primary key"},
            {"layer":"bronze","table":name,"column":"ingested_at",   "data_type":"TIMESTAMPTZ",  "constraint":"NOT NULL DEFAULT NOW()", "references":"","description":"Ingestion timestamp"},
            {"layer":"bronze","table":name,"column":"source_system", "data_type":"VARCHAR(100)", "constraint":"NOT NULL",               "references":"","description":"Source system identifier"},
            {"layer":"bronze","table":name,"column":"is_processed",  "data_type":"BOOLEAN",      "constraint":"NOT NULL DEFAULT FALSE", "references":"","description":"Processing flag"},
            {"layer":"bronze","table":name,"column":"raw_payload",   "data_type":"JSONB",        "constraint":"NULLABLE",               "references":"","description":"Full raw source payload"},
        ]

    for t in l3.get("silver", []):
        name = t.get("table","")
        pk   = t.get("pk", f"{name}_id")
        rows.append({"layer":"silver","table":name,"column":pk,"data_type":"BIGSERIAL","constraint":"PK","references":"","description":f"Primary key for {name}"})
        for fk in t.get("fks", []):
            rows.append({"layer":"silver","table":name,"column":fk.get("column",""),"data_type":"BIGINT","constraint":"FK","references":fk.get("references",""),"description":f"FK → {fk.get('references','')}"})
        for attr in t.get("key_attributes", []):
            rows.append({"layer":"silver","table":name,"column":attr,"data_type":"VARCHAR(255)","constraint":"NULLABLE","references":"","description":f"{attr}"})
        rows += [
            {"layer":"silver","table":name,"column":"created_at","data_type":"TIMESTAMPTZ","constraint":"NOT NULL DEFAULT NOW()","references":"","description":"Record creation timestamp"},
            {"layer":"silver","table":name,"column":"updated_at","data_type":"TIMESTAMPTZ","constraint":"NOT NULL DEFAULT NOW()","references":"","description":"Last update timestamp"},
        ]

    for t in l3.get("gold", []):
        name   = t.get("table","")
        gtype  = t.get("gold_type","fact")
        pk_col = f"{name}_key" if gtype == "dimension" else f"{name}_id"
        rows.append({"layer":"gold","table":name,"column":pk_col,"data_type":"BIGSERIAL","constraint":"PK","references":"","description":"Surrogate key"})
        if gtype == "dimension":
            rows += [
                {"layer":"gold","table":name,"column":"valid_from", "data_type":"DATE",    "constraint":"NOT NULL","references":"","description":"SCD validity start"},
                {"layer":"gold","table":name,"column":"valid_to",   "data_type":"DATE",    "constraint":"NULLABLE","references":"","description":"SCD validity end"},
                {"layer":"gold","table":name,"column":"is_current", "data_type":"BOOLEAN", "constraint":"NOT NULL DEFAULT TRUE","references":"","description":"Current record flag"},
            ]
        for m in t.get("measures", []):
            rows.append({"layer":"gold","table":name,"column":m,"data_type":"NUMERIC(18,4)","constraint":"NULLABLE","references":"","description":f"Measure: {m}"})
        rows.append({"layer":"gold","table":name,"column":"created_at","data_type":"TIMESTAMPTZ","constraint":"NOT NULL DEFAULT NOW()","references":"","description":"Record creation timestamp"})

    return rows


def _enrich_relationships(rows: list, l3: dict) -> list:
    """Attach relationship metadata from L3 to each FK row in the ERD."""
    rel_map = {}
    for rel in l3.get("relationships", []):
        t1 = rel.get("from_table", "")
        t1 = ",".join(str(x) for x in t1) if isinstance(t1, list) else str(t1)
        c1 = rel.get("join_key", "")
        c1 = ",".join(str(x) for x in c1) if isinstance(c1, list) else str(c1)
        rel_map[(t1, c1)] = rel

    enriched = []
    for row in rows:
        r = dict(row)
        t2 = r.get("table", "")
        t2 = ",".join(str(x) for x in t2) if isinstance(t2, list) else str(t2)
        c2 = r.get("column", "")
        c2 = ",".join(str(x) for x in c2) if isinstance(c2, list) else str(c2)
        rel = rel_map.get((t2, c2))
        r["rel_type"]    = rel.get("type","")        if rel else ""
        r["cardinality"] = rel.get("cardinality","") if rel else ""
        r["from_layer"]  = rel.get("from_layer","")  if rel else ""
        r["to_layer"]    = rel.get("to_layer","")    if rel else ""
        enriched.append(r)
    return enriched

# ─────────────────────────────────────────────────────────────────────────────
#  CSV WRITERS
# ─────────────────────────────────────────────────────────────────────────────

ERD_FIELDS = [
    "layer", "table", "column", "data_type",
    "constraint", "references", "description",
    "rel_type", "cardinality", "from_layer", "to_layer"
]

REL_FIELDS = [
    "from_table", "from_layer", "type",
    "to_table",   "to_layer",   "join_key", "cardinality"
]

LAYER_ORDER   = {"bronze": 0, "silver": 1, "gold": 2}
COLUMN_ORDER  = {"PK": 0, "FK": 1}

def write_erd_csv(rows: list, path: str):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=ERD_FIELDS, extrasaction='ignore')
        w.writeheader()
        sorted_rows = sorted(
            rows,
            key=lambda r: (
                LAYER_ORDER.get(r.get("layer",""), 9),
                r.get("table",""),
                COLUMN_ORDER.get(r.get("constraint","").upper()[:2], 2)
            )
        )
        w.writerows(sorted_rows)
    print(f"    saved → {os.path.basename(path)}")


def write_rel_csv(l3: dict, path: str):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=REL_FIELDS, extrasaction='ignore')
        w.writeheader()
        for rel in l3.get("relationships", []):
            w.writerow({k: rel.get(k,"") for k in REL_FIELDS})
    print(f"    saved → {os.path.basename(path)}")


def write_arch_json(parsed, l1, l2, l3, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(
            {"parsed": parsed, "l1": l1, "l2": l2, "l3": l3},
            f, indent=2, ensure_ascii=False
        )
    print(f"    saved → {os.path.basename(path)}")

# ─────────────────────────────────────────────────────────────────────────────
#  INPUT READER
# ─────────────────────────────────────────────────────────────────────────────

def read_input(args) -> str:
    if args.file:
        if not os.path.exists(args.file):
            print(f"  [ERR] File not found: {args.file}"); sys.exit(1)
        with open(args.file, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        print(f"  Loaded: {args.file}  ({len(text)} chars)")
        return text
    if args.prompt:
        return args.prompt
    print("\n  Paste interview transcript. Type 'done' or blank line to submit.\n")
    lines = []
    while True:
        try:
            line = input("  > ")
            if line.strip().lower() == 'done' or (not line and lines):
                break
            lines.append(line)
        except KeyboardInterrupt:
            print("\n  Exiting."); sys.exit(0)
    return "\n".join(lines).strip()
class KAGStore:
    def __init__(self, db_path):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # 1. Business Context (Why)
            cursor.execute("""CREATE TABLE IF NOT EXISTS kag_value_drivers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                business_name TEXT,
                category TEXT, 
                content TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )""")

            # 2. Business Capabilities (What)
            cursor.execute("""CREATE TABLE IF NOT EXISTS kag_capabilities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain_name TEXT,
                description TEXT,
                processes TEXT, 
                entities_covered TEXT, 
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )""")

            # 3. Domain Data Assets (Where) - The ERD
            cursor.execute("""CREATE TABLE IF NOT EXISTS kag_erd_columns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                layer TEXT, 
                table_name TEXT,
                column_name TEXT,
                data_type TEXT,
                col_constraint TEXT,
                ref_table_col TEXT,
                description TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )""")

            # 4. Relationships
            cursor.execute("""CREATE TABLE IF NOT EXISTS kag_relationships (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                from_table TEXT,
                to_table TEXT,
                rel_type TEXT,
                join_key TEXT,
                cardinality TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )""")
            conn.commit()

    def save_knowledge(self, l1, l2, l3, erd):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            biz_name = l1.get("business_name", "Unknown")

            # Store L1: Value Drivers
            for goal in l1.get("strategic_goals", []):
                cursor.execute("INSERT INTO kag_value_drivers (business_name, category, content) VALUES (?,?,?)", (biz_name, 'goal', goal))
            for kpi in l1.get("kpis", []):
                cursor.execute("INSERT INTO kag_value_drivers (business_name, category, content) VALUES (?,?,?)", (biz_name, 'kpi', kpi))
            for pp in l1.get("pain_points", []):
                cursor.execute("INSERT INTO kag_value_drivers (business_name, category, content) VALUES (?,?,?)", (biz_name, 'pain_point', pp))

            # Store L2: Capabilities
            for d in l2.get("domains", []):
                cursor.execute("""INSERT INTO kag_capabilities (domain_name, description, processes, entities_covered) 
                                  VALUES (?,?,?,?)""", 
                               (d.get("name"), d.get("description"), json.dumps(d.get("processes")), json.dumps(d.get("entities_covered"))))

            # Store L3/L4: ERD Columns
            for col in erd:
                cursor.execute("""INSERT INTO kag_erd_columns (layer, table_name, column_name, data_type, col_constraint, ref_table_col, description) 
                                  VALUES (?,?,?,?,?,?,?)""", 
                               (col.get("layer"), col.get("table"), col.get("column"), col.get("data_type"), 
                                col.get("constraint"), col.get("references"), col.get("description")))

            # Store Relationships
            for rel in l3.get("relationships", []):
                cursor.execute("""INSERT INTO kag_relationships (from_table, to_table, rel_type, join_key, cardinality) 
                                  VALUES (?,?,?,?,?)""", 
                               (rel.get("from_table"), rel.get("to_table"), rel.get("type"), rel.get("join_key"), rel.get("cardinality")))
            
            conn.commit()

# ─────────────────────────────────────────────────────────────────────────────
#  MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

DB_NAME = "enterprise_knowledge_kag.db"

def run(interview_text: str):
    print("\n  [KAG PIPELINE START]")
    
    # 1. Run AI Analysis (Assuming these functions exist in your main script)
    parsed = parse_interview(interview_text)
    l1 = run_layer1(parsed)
    l2 = run_layer2(parsed, l1)
    l3 = run_layer3(parsed, l1, l2)
    erd = run_layer4(parsed, l1, l2, l3)

    # 2. Persist to SQLite KAG Store
    print(f"  [KAG] Persisting knowledge to {DB_NAME}...")
    
    # FIX: Pass DB_NAME to the constructor
    store = KAGStore(DB_NAME) 
    store.save_knowledge(l1, l2, l3, erd)

    # 3. Quick Stats
    # FIX: Changed 'kag_data_assets' to 'kag_erd_columns' to match the schema above
    with sqlite3.connect(DB_NAME) as conn:
        goals = conn.execute("SELECT COUNT(*) FROM kag_value_drivers WHERE category='goal'").fetchone()[0]
        cols  = conn.execute("SELECT COUNT(*) FROM kag_erd_columns").fetchone()[0]
        
    print(f"\n  [KAG] Saved to {DB_NAME}")

if __name__ == "__main__":
    load_env()
    parser = argparse.ArgumentParser(
        description="4-Layer ERD Agent — Medallion Architecture → CSV"
    )
    parser.add_argument("--prompt", "-p", help="Inline interview or requirements text")
    parser.add_argument("--file",   "-f", help="Path to interview transcript (.txt / .md)")
    args   = parser.parse_args()
    text   = read_input(args)
    if not text:
        print("  [ERR] Empty input."); sys.exit(0)
    run(text)