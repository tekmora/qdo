# Configure QDO for your cluster

[QDO](README.md) / Cluster configuration · [Controller guide](apps/ai/qdo/README.md)

Keep deployment settings in your own values file. The examples below show an instance that watches one GPU. Replace the service names and node label with those from your cluster.

```yaml
enforce: false
llamaSwap:
  baseUrl: http://llama-swap.ai.svc.cluster.local:80
controller:
  vram:
    nodeScope: gpu-node-2
  pool:
    lanes:
      - name: b60
        source: prometheus-xe
        nodeScope: gpu-node-2
```

## Before you install

1. Check that the [llama-swap](https://github.com/mostlygeek/llama-swap) endpoint serves the model names in `arbitratedModels`. Keep `controller.coResidency.allowedSets` aligned with its placement matrix.
2. Set `controller.vram.prometheusUrl` and the memory queries in [values.yaml](apps/ai/qdo/values.yaml). Verify that the queries select the correct node and serving pods. For other metrics, adapt both the local and pool queries.
3. Set `controller.fence.redis.host` and `controller.fence.redis.passwordSecret` to an existing Redis service and Kubernetes Secret in the deployment namespace. Never commit a password. Use a separate Redis instance for testing.
4. Review the monitoring resources and resource limits. Save your overrides outside the checkout as `qdo-local.yaml`.

```sh
helm lint --strict apps/ai/qdo -f ../qdo-local.yaml
helm template qdo apps/ai/qdo --namespace ai -f ../qdo-local.yaml
```

## Roll out one lane

Install the chart with the reviewed values. Check that `qdo_enforce_enabled` is zero and compare the [metrics](apps/ai/qdo/README.md#metrics) against observed requests. Observation mode suppresses model loads and unloads, but can publish state to Redis.

```sh
helm upgrade --install qdo apps/ai/qdo --namespace ai -f ../qdo-local.yaml
```

Enable `enforce` only after verifying the queue signal and the in-flight request count. Return it to `false` to stop QDO from changing model residency. To add a second lane, give it a distinct instance name and endpoint, as in [values-b580.yaml](apps/ai/qdo/values-b580.yaml). Keep the pool list identical across instances.
