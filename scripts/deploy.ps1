[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("build-image", "push-image", "deploy", "verify", "clean")]
    [string]$Command = "build-image",
    [string]$StackName = "traceloop",
    [string]$Stage = "dev",
    [string]$Region = "us-east-1",
    [string]$AccountId = "",
    [string]$ImageTag = "latest",
    [string]$Repository = "traceloop-worker"
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Message) {
    Write-Host "[deploy] $Message"
}

function Require-Aws {
    if (-not (Get-Command aws -ErrorAction SilentlyContinue)) { throw "aws CLI required" }
}
function Require-Sam {
    if (-not (Get-Command sam -ErrorAction SilentlyContinue)) { throw "sam CLI required" }
}

function Build-Image {
    Write-Step "stack=$StackName-$Stage region=$Region"
    docker buildx build --platform linux/arm64 -f Dockerfile.graviton -t "${Repository}:${ImageTag}" --load .
    Write-Step "built ${Repository}:${ImageTag}"
}

function Push-Image {
    if (-not $AccountId) { throw "AccountId is required for push-image" }
    Require-Aws
    $registry = "$AccountId.dkr.ecr.$Region.amazonaws.com"
    $repoUri = "$registry/$Repository"
    aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin $registry
    aws ecr describe-repositories --repository-names $Repository --region $Region *> $null
    if ($LASTEXITCODE -ne 0) {
        aws ecr create-repository --repository-name $Repository --region $Region
    }
    docker tag "${Repository}:${ImageTag}" "${repoUri}:${ImageTag}"
    docker push "${repoUri}:${ImageTag}"
    Write-Step "pushed ${repoUri}:${ImageTag}"
}

function Deploy-Stack {
    Require-Sam
    sam build --use-container
    sam deploy --stack-name "$StackName-$Stage" --region $Region --capabilities CAPABILITY_IAM --resolve-s3 --no-fail-on-empty-changeset
}

function Verify-Stack {
    Require-Aws
    aws cloudformation describe-stacks --stack-name "$StackName-$Stage" --region $Region --query "Stacks[0].Outputs" --output table
}

function Clean-Stack {
    Require-Sam
    Write-Host "DESTRUCTIVE: deleting $StackName-$Stage in $Region"
    Start-Sleep -Seconds 3
    sam delete --stack-name "$StackName-$Stage" --region $Region --no-prompts
}

switch ($Command) {
    "build-image" { Build-Image }
    "push-image" { Push-Image }
    "deploy" { Deploy-Stack }
    "verify" { Verify-Stack }
    "clean" { Clean-Stack }
}
