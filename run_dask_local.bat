@echo off
REM ═══════════════════════════════════════════════════════════════════════════
REM  run_dask_local.bat  —  Starts a local Dask Scheduler + 4 Workers
REM  Run this BEFORE launching main.py when using Dask Distributed mode.
REM
REM  Usage:
REM    1. Open a Command Prompt in the project root.
REM    2. Run:  run_dask_local.bat
REM    3. Wait ~3 seconds for the scheduler to start.
REM    4. In a separate terminal run:  python main.py
REM    5. Select "Dask Distributed" mode in the GUI.
REM    6. When done, close this window to stop all workers.
REM ═══════════════════════════════════════════════════════════════════════════

echo [PDCS] Starting Dask Scheduler on localhost:8786 ...
start "Dask Scheduler" cmd /k "dask-scheduler --port 8786"

timeout /t 3 /nobreak > nul

echo [PDCS] Starting Dask Workers (4 workers, 1 thread each) ...
start "Dask Worker 1" cmd /k "dask-worker localhost:8786 --nthreads 1 --memory-limit 2GB --name worker-1"
start "Dask Worker 2" cmd /k "dask-worker localhost:8786 --nthreads 1 --memory-limit 2GB --name worker-2"
start "Dask Worker 3" cmd /k "dask-worker localhost:8786 --nthreads 1 --memory-limit 2GB --name worker-3"
start "Dask Worker 4" cmd /k "dask-worker localhost:8786 --nthreads 1 --memory-limit 2GB --name worker-4"

echo.
echo [PDCS] Dask cluster started!
echo   Scheduler dashboard: http://localhost:8787/status
echo   Workers: 4 x 1 thread  (adjust above to match your CPU count)
echo.
echo   Open another terminal and run:  python main.py
echo   Then select "Dask Distributed" execution mode.
echo.
echo [PDCS] Close this window to shut down the entire cluster.
pause
