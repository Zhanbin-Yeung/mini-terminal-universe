#!/usr/bin/env bash
# Run project-local Harbor with a MINIMAL environment, so no unrelated provider credentials or base URLs
# from .env (e.g. OPENAI_API_KEY / OPENAI_BASE_URL) can be picked up by the agent's model connection.
#
#   vm/harbor_run.sh teacher-nothink <harbor run args...>   # the re-solve teacher: DeepSeek V4.1-Flash, thinking off
#   vm/harbor_run.sh teacher <harbor run args...>   # DeepSeek V4.1-Flash teacher with thinking, api.deepseek.com
#   vm/harbor_run.sh student <harbor run args...>   # local vLLM through the tunnel (127.0.0.1:18000)
#   MTU_MODEL=hosted_vllm/<adapter name> vm/harbor_run.sh student ...   # evaluate an adapter served by vLLM
#   MTU_MODEL is read by `student` only (default hosted_vllm/qwen3.5-4b = base). Harbor records the model in the
#   job's config.json, and `resume-vllm` uses that recorded model.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="$1"; shift
get_key() { grep -E "^(export )?$1=" "$ROOT/.env" | tail -1 | sed -E "s/^(export )?$1=//; s/^[\"']//; s/[\"']$//"; }

BASE_ENV=(PATH="$PATH" HOME="$HOME" USER="${USER:-}" LANG="${LANG:-C.UTF-8}" PYTHONPATH="$ROOT"
          DOCKER_HOST="${DOCKER_HOST:-}" TERM="${TERM:-dumb}")
case "$MODE" in
  teacher)
    exec env -i "${BASE_ENV[@]}" DEEPSEEK_API_KEY="$(get_key DEEPSEEK_API_KEY)" \
      "$ROOT/vm/.venv-harbor/bin/harbor" run \
      --agent pipeline.harbor_agents.mtu_terminus2:MtuTeacherTerminus2 \
      -m deepseek/deepseek-flash --api-key-name DEEPSEEK_API_KEY --base-url https://api.deepseek.com \
      --ak store_all_messages=true \
      "$@" ;;
  student)        # trained students: our template on the server, history think sent back inline
    MODEL="${MTU_MODEL-hosted_vllm/qwen3.5-4b}"   # set but empty or malformed is an error, never a silent base run
    [[ $MODEL =~ ^hosted_vllm/[A-Za-z0-9._-]{1,63}$ ]] || { echo "bad MTU_MODEL '$MODEL' (want hosted_vllm/<name>)" >&2; exit 2; }
    exec env -i "${BASE_ENV[@]}" VLLM_API_KEY=dummy \
      "$ROOT/vm/.venv-harbor/bin/harbor" run \
      --agent pipeline.harbor_agents.mtu_terminus2:MtuStudentTerminus2 \
      --ak 'model_info={"max_input_tokens":40960,"max_output_tokens":40960,"input_cost_per_token":0,"output_cost_per_token":0}' \
      -m "$MODEL" --api-key-name VLLM_API_KEY --base-url http://127.0.0.1:18000/v1 \
      "$@" ;;
  base-native)    # Base in its native setup: official template on the server, no history think
    [ -z "${MTU_MODEL+x}" ] || { echo "base-native always runs the base model: unset MTU_MODEL" >&2; exit 2; }
    exec env -i "${BASE_ENV[@]}" VLLM_API_KEY=dummy \
      "$ROOT/vm/.venv-harbor/bin/harbor" run \
      --agent pipeline.harbor_agents.mtu_terminus2:MtuTeacherTerminus2 \
      --ak 'model_info={"max_input_tokens":40960,"max_output_tokens":40960,"input_cost_per_token":0,"output_cost_per_token":0}' \
      -m hosted_vllm/qwen3.5-4b --api-key-name VLLM_API_KEY --base-url http://127.0.0.1:18000/v1 \
      "$@" ;;
  teacher-nothink) # every re-solve: the same teacher with thinking DISABLED at generation (DeepSeek `thinking` switch)
    exec env -i "${BASE_ENV[@]}" DEEPSEEK_API_KEY="$(get_key DEEPSEEK_API_KEY)" \
      "$ROOT/vm/.venv-harbor/bin/harbor" run \
      --agent pipeline.harbor_agents.mtu_terminus2:MtuTeacherTerminus2 \
      -m deepseek/deepseek-flash --api-key-name DEEPSEEK_API_KEY --base-url https://api.deepseek.com \
      --ak store_all_messages=true \
      --ak 'llm_call_kwargs={"extra_body":{"thinking":{"type":"disabled"}}}' \
      "$@" ;;
  resume-teacher) # resume a teacher job (agent/model config is read from the job's config.json)
    exec env -i "${BASE_ENV[@]}" DEEPSEEK_API_KEY="$(get_key DEEPSEEK_API_KEY)" \
      "$ROOT/vm/.venv-harbor/bin/harbor" job resume -f CancelledError "$@" ;;
  resume-vllm)    # resume a student/base job against the local vLLM tunnel
    [ -z "${MTU_MODEL+x}" ] || { echo "resume-vllm uses the model in the job's config.json: unset MTU_MODEL" >&2; exit 2; }
    exec env -i "${BASE_ENV[@]}" VLLM_API_KEY=dummy \
      "$ROOT/vm/.venv-harbor/bin/harbor" job resume -f CancelledError "$@" ;;
  *) echo "usage: $0 teacher|student|base-native|resume-teacher|resume-vllm <args>"; exit 2 ;;
esac
