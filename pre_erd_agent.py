import os
import sys
import json
import argparse
import erd_agent

TRANSCRIPT_SYS = """You are an expert Data Architect and Business Analyst.
Analyze the provided interview transcript and extract the following:
1. The core business problem or objective.
2. The current pain points or limitations.
3. The main stakeholders.
4. The key domains or systems mentioned.

Return ONLY a valid JSON object:
{
    "business_name": "...",
    "objective": "...",
    "pain_points": ["..."],
    "stakeholders": ["..."],
    "domains": ["..."]
}"""

ENTITY_SYS = """You are a Data Modeler.
Based on the transcript, identify the core business entities, their key attributes (if mentioned), and relationships.
Return ONLY a valid JSON object:
{
    "entities": [
        {
            "name": "EntityName",
            "attributes": ["attr1", "attr2"],
            "description": "..."
        }
    ],
    "relationships": [
        {
            "from": "EntityName",
            "to": "AnotherEntity",
            "type": "1:N or M:N",
            "description": "..."
        }
    ]
}"""

READINESS_SYS = """You are a Lead Data Architect.
Evaluate the extracted entities and business context to determine if there is enough information to build a complete Enterprise Data Warehouse schema (Source, Bronze, Silver, Gold, Platinum).
Score readiness from 0 to 100.
Identify missing architectural context (e.g., missing keys, unclear relationships, missing KPI formulas) and provide specific questions to ask stakeholders.
Return ONLY a valid JSON object:
{
    "readiness_score": 85,
    "missing_context": ["..."],
    "recommendations_to_ask": ["..."]
}"""

def run_analysis(transcript: str):
    erd_agent.log("=== PHASE 1: Transcript Analysis ===")
    raw_ctx = erd_agent.ollama(TRANSCRIPT_SYS, transcript, "Transcript Analysis")
    ctx = erd_agent.clean_json(raw_ctx) or {}
    
    erd_agent.log("=== PHASE 2: Entity Extraction ===")
    raw_ent = erd_agent.ollama(ENTITY_SYS, transcript, "Entity Extraction")
    ent = erd_agent.clean_json(raw_ent) or {}
    
    erd_agent.log("=== PHASE 3: Readiness Evaluation ===")
    eval_prompt = f"Transcript:\n{transcript}\n\nContext:\n{json.dumps(ctx)}\n\nEntities:\n{json.dumps(ent)}"
    raw_readiness = erd_agent.ollama(READINESS_SYS, eval_prompt, "Readiness Evaluation")
    readiness = erd_agent.clean_json(raw_readiness) or {}
    
    return ctx, ent, readiness

def format_for_erd(ctx, ent):
    """Converts the extracted KAG context into a super-prompt for the ERD agent."""
    prompt = f"Business Name: {ctx.get('business_name', 'System')}\n"
    prompt += f"Objective: {ctx.get('objective', '')}\n"
    prompt += f"Pain Points: {', '.join(ctx.get('pain_points', []))}\n"
    prompt += f"Stakeholders: {', '.join(ctx.get('stakeholders', []))}\n"
    prompt += f"Domains: {', '.join(ctx.get('domains', []))}\n\n"
    
    prompt += "Key Entities and Attributes:\n"
    for e in ent.get('entities', []):
        prompt += f"- {e.get('name')}: {e.get('description')} (Attributes: {', '.join(e.get('attributes', []))})\n"
        
    prompt += "\nRelationships:\n"
    for r in ent.get('relationships', []):
        prompt += f"- {r.get('from')} -> {r.get('to')} ({r.get('type')}): {r.get('description')}\n"
        
    return prompt

if __name__ == "__main__":
    erd_agent.load_env()
    
    parser = argparse.ArgumentParser(description="Pre-ERD Transcript Analyzer (KAG Approach)")
    parser.add_argument("file", help="Path to transcript file (.txt)")
    parser.add_argument("--auto-run", action="store_true", help="Automatically run the ERD generation if readiness is >= 70")
    parser.add_argument("--threshold", type=int, default=70, help="Minimum readiness score to allow auto-run (default: 70)")
    args = parser.parse_args()
    
    if not os.path.exists(args.file):
        print(f"File not found: {args.file}")
        sys.exit(1)
        
    with open(args.file, 'r', encoding='utf-8') as f:
        transcript = f.read()
        
    erd_agent.log(f"Processing transcript: {os.path.basename(args.file)}")
    ctx, ent, readiness = run_analysis(transcript)
    
    print("\n" + "="*60)
    print("📋 ANALYSIS RESULTS (KAG Pipeline)")
    print("="*60)
    print(f"Business: {ctx.get('business_name', 'Unknown')}")
    print(f"Objective: {ctx.get('objective', 'Unknown')}")
    
    print("\n🏢 IDENTIFIED ENTITIES")
    for e in ent.get('entities', []):
        attrs = ", ".join(e.get('attributes', []))
        print(f"  - {e.get('name')} {f'[{attrs}]' if attrs else ''}")
        
    score = readiness.get('readiness_score', 0)
    print("\n📊 READINESS SCORE:", score, "/ 100")
    
    if readiness.get('missing_context'):
        print("\n⚠️ MISSING CONTEXT:")
        for m in readiness.get('missing_context', []):
            print(f"  - {m}")
            
    if readiness.get('recommendations_to_ask'):
        print("\n💡 RECOMMENDATIONS (Questions for stakeholders):")
        for r in readiness.get('recommendations_to_ask', []):
            print(f"  - {r}")
            
    erd_prompt = format_for_erd(ctx, ent)
    
    if args.auto_run:
        if score >= args.threshold:
            print(f"\n🚀 Readiness score ({score}) meets threshold ({args.threshold}). Proceeding to ERD generation...")
            erd_agent.run(erd_prompt)
        else:
            print(f"\n❌ Readiness score ({score}) is below threshold ({args.threshold}). Please gather more requirements before generating ERD.")
            print("\nGenerated Prompt for ERD Agent (if you wish to force it later):")
            print("-" * 60)
            print(erd_prompt)
            print("-" * 60)
    else:
        print("\nGenerated Prompt for ERD Agent:")
        print("-" * 60)
        print(erd_prompt)
        print("-" * 60)
        print("\nTo generate ERD, run this script with --auto-run, or copy the above prompt and run erd_agent.py.")
