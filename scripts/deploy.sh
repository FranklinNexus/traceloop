#!/usr/bin/env bash
set -euo pipefail

# Idempotent TraceLoop build/deploy helpers. No credentials are stored here.
STACK_NAME="${STACK_NAME:-traceloop}"
STAGE="${STAGE:-dev}"
REGION="${REGION:-us-east-1}"
ACCOUNT_ID="${ACCOUNT_ID:-}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
REPOSITORY="${REPOSITORY:-traceloop-worker}"

usage() {
  sed -n '2,18p' "$0"
}

require_vars() {
  : "${STACK_NAME:?}" "${STAGE:?}" "${REGION:?}"
  echo "[deploy] stack=${STACK_NAME}-${STAGE} region=${REGION}"
}

require_aws() { command -v aws >/dev/null 2>&1 || { echo "aws CLI required"; exit 1; }; }
require_sam() { command -v sam >/dev/null 2>&1 || { echo "sam CLI required"; exit 1; }; }

build_image() {
  require_vars
  docker buildx build --platform linux/arm64 \
    -f Dockerfile.graviton -t "${REPOSITORY}:${IMAGE_TAG}" --load .
  echo "[deploy] built ${REPOSITORY}:${IMAGE_TAG}"
}

push_image() {
  require_vars; require_aws
  : "${ACCOUNT_ID:?set ACCOUNT_ID (12-digit)}"
  local registry="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"
  local repo_uri="${registry}/${REPOSITORY}"
  aws ecr get-login-password --region "${REGION}" \
    | docker login --username AWS --password-stdin "${registry}"
  aws ecr describe-repositories --repository-names "${REPOSITORY}" --region "${REGION}" >/dev/null 2>&1 \
    || aws ecr create-repository --repository-name "${REPOSITORY}" --region "${REGION}"
  docker tag "${REPOSITORY}:${IMAGE_TAG}" "${repo_uri}:${IMAGE_TAG}"
  docker push "${repo_uri}:${IMAGE_TAG}"
  echo "[deploy] pushed ${repo_uri}:${IMAGE_TAG}"
}

deploy_stack() {
  require_vars; require_sam
  sam build --use-container
  sam deploy \
    --stack-name "${STACK_NAME}-${STAGE}" \
    --region "${REGION}" \
    --capabilities CAPABILITY_IAM \
    --resolve-s3 \
    --no-fail-on-empty-changeset
}

verify_stack() {
  require_vars; require_aws
  aws cloudformation describe-stacks --stack-name "${STACK_NAME}-${STAGE}" --region "${REGION}" \
    --query 'Stacks[0].Outputs' --output table
}

clean_stack() {
  require_vars; require_sam
  echo "DESTRUCTIVE: deleting ${STACK_NAME}-${STAGE} in ${REGION} (Ctrl-C to abort)"
  sleep 3
  sam delete --stack-name "${STACK_NAME}-${STAGE}" --region "${REGION}" --no-prompts
}

main() {
  cmd="${1:-}"
  case "${cmd}" in
    build-image) build_image ;;
    push-image) push_image ;;
    deploy) deploy_stack ;;
    verify) verify_stack ;;
    clean) clean_stack ;;
    *) usage; exit 2 ;;
  esac
}

main "$@"
