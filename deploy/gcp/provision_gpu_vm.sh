#!/usr/bin/env bash
set -euo pipefail

# Provision a Google Cloud NVIDIA GPU VM (L4, A100, or H100) for CUDA validation.
# Usage:
#   PROJECT_ID=my-gcp-project ZONE=us-central1-a GPU_TYPE=nvidia-l4 MACHINE_TYPE=g2-standard-8 ./deploy/gcp/provision_gpu_vm.sh

PROJECT_ID="${PROJECT_ID:?Set PROJECT_ID}"
ZONE="${ZONE:-us-central1-a}"
INSTANCE_NAME="${INSTANCE_NAME:-agent-infer-gpu}"
GPU_TYPE="${GPU_TYPE:-nvidia-l4}"
GPU_COUNT="${GPU_COUNT:-1}"
MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-8}"
BOOT_DISK_SIZE="${BOOT_DISK_SIZE:-200GB}"

echo "Creating GCP GPU instance '$INSTANCE_NAME' ($MACHINE_TYPE + ${GPU_COUNT}x $GPU_TYPE) in $ZONE..."

gcloud compute instances create "$INSTANCE_NAME" \
  --project="$PROJECT_ID" \
  --zone="$ZONE" \
  --machine-type="$MACHINE_TYPE" \
  --accelerator="type=${GPU_TYPE},count=${GPU_COUNT}" \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size="$BOOT_DISK_SIZE" \
  --boot-disk-type=pd-ssd \
  --metadata="install-nvidia-driver=True" \
  --scopes=https://www.googleapis.com/auth/cloud-platform

echo "Instance created. Connect with:"
echo "  gcloud compute ssh $INSTANCE_NAME --project=$PROJECT_ID --zone=$ZONE"
echo "Teardown when done:"
echo "  gcloud compute instances delete $INSTANCE_NAME --project=$PROJECT_ID --zone=$ZONE --quiet"
