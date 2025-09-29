# invoke.py (ChemGraph)

import os
import time

from chemgraph.agent.llm_agent import ChemGraph

# DREAMS-style globals the tools expect
from chemgraph.var import OTHER_GLOBAL_VARIABLES  # holds PSEUDO_DIR etc.
from chemgraph.utils.canvas import CANVAS              # shared scratchpad
from chemgraph.utils.utils_dreams import initialize_database

import yaml

if __name__ == "__main__":
    
    with open("config_var.yaml") as f:
        config_var = yaml.load(f, Loader=yaml.FullLoader)

    # ---------- ONE-TIME ENV SETUP (matches DREAMS invoke) ----------
    # 1) Working directory (change if you like)
    WORKING_DIRECTORY = config_var["dir"]
    assert WORKING_DIRECTORY, "Please set a valid WORKING_DIRECTORY path"
    os.environ["OMP_NUM_THREADS"] = "1"

    # 2) Pseudopotential directory (MUST exist)
    #    Use your cluster’s UPF location. This must match what DREAMS used.
    OTHER_GLOBAL_VARIABLES["PSEUDO_DIR"] = config_var["pseudo_pot"]

    # 3) Fresh working dir + CANVAS wiring
    if os.path.exists(WORKING_DIRECTORY):
        os.system(f"rm -rf {WORKING_DIRECTORY}")
    os.makedirs(WORKING_DIRECTORY, exist_ok=False)
    CANVAS.set_working_directory(WORKING_DIRECTORY)

    # 4) Resource DB bootstrap (used by add_resource_suggestion / submit_and_monitor_job)
    db_file = os.path.join(WORKING_DIRECTORY, "resource_suggestions.db")
    if os.path.exists(db_file):
        os.remove(db_file)
    initialize_database(db_file)
    # ---------------------------------------------------------------

    workflow_type = "multi_agent"
    cg = ChemGraph(
        model_name=config_var["model_name"],
        workflow_type=workflow_type,
        api_key=config_var["api_key"],
        structured_output=False,
        recursion_limit=1000,
    )

    prompt = """
    Calculate the lattice constant for Li (bcc) using QE with PBE.

    Do the following with tools only:
    1) Build bcc Li using initial a0 = 3.451 Å.
    2) Convergence test: k-spacing = [0.10, 0.15, 0.20, 0.25, 0.30], ecutwfc (Ry) = [40, 60, 80, 100, 120].
    - Generate inputs, add resource hints, submit & monitor.
    3) Choose settings with 1.0 meV/atom threshold using get_kspacing_ecutwfc.
    4) EOS: generate inputs with chosen k-spacing/ecutwfc, submit & monitor.
    5) Compute lattice constant with calculate_lc and report (Å) plus deviation from 3.451 Å.

    Constraints:
    - Do not call submission tools before inputs exist.
    - Stop calling tools once each step completes; summarize paths & parameters, then continue.
    """

    print("Start, check the log file for details")
    log_filename = f"./logging_agent/chemgraph_stream_{int(time.time())}.log"
    os.makedirs("./logging_agent", exist_ok=True)

    with open(log_filename, "a") as log_file:
        log_file.write(f"=== Session started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")
        for s in cg.workflow.stream(
            {"messages": prompt},
            stream_mode="values",
            config={"configurable": {"thread_id": "1"}, "recursion_limit": 1000},
        ):
            if "messages" in s:
                # mirror DREAMS-like streaming log
                log_file.write(repr(s["messages"][-1]) + "\n----\n")
                log_file.flush()
        log_file.write(f"=== Session ended at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n\n")

    # Or, if you just want the final return value:
    # result = cg.run(prompt, config={"configurable": {"thread_id": "1"}, "recursion_limit": 1000})
    # print(result)
    print("End, check the log file for details")
