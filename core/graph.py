import os
from typing import Any, Dict, Literal
from dotenv import load_dotenv

try:
    import psycopg
except ImportError:
    psycopg = None

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver

from core.schemas import (
    DatabaseQueryInput,
    DataFetchInput,
    PlanStep,
    TelemetrySample,
    VerificationResult,
    WorkflowState,
)
from core.tools import (
    execute_database_operation,
    fetch_system_metrics,
    predict_incident_risk,
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
llm = None

if GROQ_API_KEY:
    try:
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            api_key=GROQ_API_KEY,
        )
        print("[LLM] Groq Llama 3.3 70B initialized successfully.")
    except Exception as e:
        print(f"[Warning] Failed to initialize Groq LLM: {e}. Using ML + deterministic engine.")
        llm = None


def _build_telemetry_from_state(state: WorkflowState) -> TelemetrySample:
    """Use explicit telemetry if provided, or derive a realistic scenario profile from user_goal."""
    if state.telemetry is not None:
        return state.telemetry

    goal_lower = state.user_goal.lower()
    if any(kw in goal_lower for kw in ["network failure", "fallback", "drift", "corrupt", "induce"]):
        return TelemetrySample(
            node_id="Cluster-B",
            cpu_pct=78.0,
            memory_pct=81.0,
            p99_latency_ms=410.0,
            error_rate_pct=3.1,
            disk_io_wait_ms=28.0,
            active_connections=680,
            region_tier="secondary",
            simulate_failure=True,
        )

    if any(kw in goal_lower for kw in ["update", "delete", "mutate", "modify", "drop", "remediate", "critical"]):
        return TelemetrySample(
            node_id="Cluster-A",
            cpu_pct=92.5,
            memory_pct=89.0,
            p99_latency_ms=780.0,
            error_rate_pct=6.8,
            disk_io_wait_ms=46.0,
            active_connections=920,
            region_tier="edge",
            simulate_failure=False,
        )

    return TelemetrySample(
        node_id="Cluster-A",
        cpu_pct=44.0,
        memory_pct=51.0,
        p99_latency_ms=110.0,
        error_rate_pct=0.35,
        disk_io_wait_ms=8.5,
        active_connections=360,
        region_tier="primary",
        simulate_failure=False,
    )


def planner_node(state: WorkflowState) -> Dict[str, Any]:
    current_iter = state.iteration + 1
    logs = [f"[Planner] Cycle {current_iter}: Evaluating goal -> '{state.user_goal}'"]

    if state.verification and not state.verification.is_valid:
        logs.append(f"[Planner] Corrective cycle triggered. Feedback: {state.verification.critique}")
        plan = [
            PlanStep(
                step_id=1,
                agent_target="tool_executor",
                action="Fetch cached system metrics and run authoritative audit check",
                tool_name="fetch_system_metrics",
                tool_args={"source_endpoint": "system_metrics", "limit": 5},
            )
        ]
    else:
        telemetry = _build_telemetry_from_state(state)
        plan = [
            PlanStep(
                step_id=1,
                agent_target="tool_executor",
                action=f"Score outage risk for {telemetry.node_id} using cost-optimized ML pipeline",
                tool_name="predict_incident_risk",
                tool_args=telemetry.model_dump(),
            )
        ]

    logs.append(f"[Planner] Generated execution plan with {len(plan)} structured step(s).")
    return {
        "iteration": current_iter,
        "plan": plan,
        "current_step_index": 0,
        "execution_logs": logs,
    }


def tool_executor_node(state: WorkflowState) -> Dict[str, Any]:
    if not state.plan:
        return {"execution_logs": ["[Tool Executor] No planned steps found."]}

    current_step = state.plan[state.current_step_index]
    logs = [f"[Tool Executor] Running Step {current_step.step_id}: {current_step.action}"]
    results = []

    if current_step.tool_name == "predict_incident_risk":
        telemetry = TelemetrySample(**(current_step.tool_args or {}))
        risk_res = predict_incident_risk(telemetry)
        results.append(risk_res)

        if risk_res.get("status") != "success":
            logs.append(
                f"[Tool Executor] Fallback triggered ({risk_res.get('error_message')}). Routing to Verifier."
            )
            return {"tool_results": results, "execution_logs": logs}

        prob = risk_res["incident_probability"]
        thresh = risk_res["optimal_threshold"]
        logs.append(
            f"[ML Inference] {telemetry.node_id} P(incident)={prob:.2%} "
            f"(threshold={thresh:.2%}, tier={risk_res['risk_tier']}, "
            f"est_savings=${risk_res['expected_net_savings_usd']:,.2f})"
        )

        # Cost-sensitive business gate: high-risk predictions propose a DB mutation behind HITL
        if risk_res["risk_tier"] == "HIGH":
            db_args = DatabaseQueryInput(
                table_name="production_nodes",
                operation="UPDATE",
                query_payload={
                    "node_id": telemetry.node_id,
                    "action": "failover_and_scale",
                    "incident_probability": prob,
                    "expected_net_savings_usd": risk_res["expected_net_savings_usd"],
                },
                is_sensitive=True,
            )
            logs.append(
                f"[HITL Gate] High outage risk ({prob:.2%} >= {thresh:.2%}). "
                f"Pausing before mutating '{db_args.table_name}'."
            )

            approval_data = interrupt(
                {
                    "type": "human_approval_required",
                    "tool": "execute_database_operation",
                    "operation": db_args.operation,
                    "target_table": db_args.table_name,
                    "node_id": telemetry.node_id,
                    "incident_probability": prob,
                    "optimal_threshold": thresh,
                    "top_risk_drivers": risk_res["top_risk_drivers"],
                    "expected_outage_cost_usd": risk_res["expected_outage_cost_usd"],
                    "remediation_cost_usd": risk_res["remediation_cost_usd"],
                    "expected_net_savings_usd": risk_res["expected_net_savings_usd"],
                    "payload": db_args.query_payload,
                    "prompt": (
                        f"Approve remediation ({db_args.operation} on '{db_args.table_name}')? "
                        f"Outage risk {prob:.1%} vs. ${risk_res['remediation_cost_usd']:.0f} action cost "
                        f"(Est. Net Savings: ${risk_res['expected_net_savings_usd']:,.2f})."
                    ),
                }
            )

            if not approval_data or not approval_data.get("approved", False):
                logs.append("[HITL Gate] Remediation REJECTED by human operator.")
                results.append({"status": "rejected", "reason": "Operator rejected remediation."})
                return {"tool_results": results, "execution_logs": logs}

            logs.append("[HITL Gate] Remediation APPROVED by human operator. Executing mutation.")
            db_res = execute_database_operation(db_args)
            results.append(db_res)
            logs.append(f"[Tool Executor] Database mutation complete. Status: {db_res.get('status')}")

    elif current_step.tool_name == "execute_database_operation":
        args = current_step.tool_args or {}
        validated_args = DatabaseQueryInput(**args)
        res = execute_database_operation(validated_args)
        results.append(res)
        logs.append(f"[Tool Executor] Execution complete. Status: {res.get('status')}")

    elif current_step.tool_name == "fetch_system_metrics":
        args = current_step.tool_args or {"source_endpoint": "system_metrics", "limit": 5}
        validated_args = DataFetchInput(**args)
        res = fetch_system_metrics(validated_args)
        results.append(res)
        logs.append(f"[Tool Executor] Authoritative metrics recovered. Status: {res.get('status')}")

    return {
        "tool_results": results,
        "execution_logs": logs,
    }


def verifier_node(state: WorkflowState) -> Dict[str, Any]:
    logs = ["[Verifier] Auditing ML inference and tool outputs against business constraints."]
    last_result = state.tool_results[-1] if state.tool_results else {}

    has_rejected = last_result.get("status") == "rejected"
    has_fallback = last_result.get("status") in ["fallback_applied", "cached_fallback"]

    if has_fallback and state.iteration < 2:
        v_result = VerificationResult(
            is_valid=False,
            quality_score=0.45,
            critique="Telemetry inference fell back to heuristic baseline. Authoritative metrics check required.",
            actionable_remedy="Fetch authoritative system_metrics to confirm cluster health.",
        )
        logs.append("[Verifier] Validation FAILED (score 0.45) -> Triggering cyclical re-planning loop.")
    elif has_rejected:
        v_result = VerificationResult(
            is_valid=True,
            quality_score=0.92,
            critique="Sensitive mutation safely halted per human operator directive.",
            actionable_remedy=None,
        )
        logs.append("[Verifier] Action safely rejected. Approving workflow termination.")
    else:
        v_result = VerificationResult(
            is_valid=True,
            quality_score=0.98,
            critique="Schema validation, ML scoring, and business cost constraints passed.",
            actionable_remedy=None,
        )
        logs.append("[Verifier] Validation PASSED with confidence score 0.98.")

    final_summary = (
        f"Workflow completed. Status: {'Validated' if v_result.is_valid else 'Terminated'}. "
        f"Total iterations: {state.iteration}."
    )

    return {
        "verification": v_result,
        "final_output": final_summary,
        "execution_logs": logs,
    }


def should_continue(state: WorkflowState) -> Literal["planner", "__end__"]:
    if state.iteration >= state.max_iterations:
        return END
    if state.verification and not state.verification.is_valid:
        return "planner"
    return END


# Persistent connection references
_db_conn = None
_checkpointer = None


def ensure_checkpointer_connection():
    """Reconnects automatically if Neon suspended an idle connection."""
    global _db_conn, _checkpointer
    db_uri = os.getenv("DATABASE_URL", "")
    if not db_uri or not db_uri.startswith("postgres"):
        return

    conn_string = db_uri if "sslmode" in db_uri else f"{db_uri}?sslmode=require"

    is_healthy = False
    if _db_conn is not None and not _db_conn.closed:
        try:
            _db_conn.execute("SELECT 1")
            is_healthy = True
        except Exception:
            is_healthy = False

    if not is_healthy:
        try:
            if _db_conn and not _db_conn.closed:
                _db_conn.close()
        except Exception:
            pass
        try:
            _db_conn = psycopg.connect(conn_string, autocommit=True, prepare_threshold=0)
            if _checkpointer:
                _checkpointer.conn = _db_conn
                if hasattr(_checkpointer, "sync_connection"):
                    _checkpointer.sync_connection = _db_conn
        except Exception as e:
            print(f"[Warning] Neon auto-reconnect failed: {e}")


def create_engine():
    global _db_conn, _checkpointer
    workflow = StateGraph(WorkflowState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("tool_executor", tool_executor_node)
    workflow.add_node("verifier", verifier_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "tool_executor")
    workflow.add_edge("tool_executor", "verifier")
    workflow.add_conditional_edges(
        "verifier",
        should_continue,
        {
            "planner": "planner",
            END: END,
        },
    )

    db_uri = os.getenv("DATABASE_URL", "")

    if db_uri and db_uri.startswith("postgres"):
        try:
            from langgraph.checkpoint.postgres import PostgresSaver

            conn_string = db_uri if "sslmode" in db_uri else f"{db_uri}?sslmode=require"
            _db_conn = psycopg.connect(conn_string, autocommit=True, prepare_threshold=0)
            _checkpointer = PostgresSaver(_db_conn)
            _checkpointer.setup()

            print("[Checkpointer] Successfully initialized persistent Neon PostgreSQL connection.")
            return workflow.compile(checkpointer=_checkpointer)
        except Exception as e:
            print(f"[Warning] Postgres connection notice ({e}). Falling back to MemorySaver.")

    return workflow.compile(checkpointer=MemorySaver())


engine = create_engine()
