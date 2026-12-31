`CrashLoopBackOff` means that Kubernetes **waits** before it starts the container again [&#91;1&#93;](<https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/#container-restarts>). Look at:

1. the last state: `kubectl get pod web -o yaml | grep -A5 lastState`  
2. its logs [&#91;2&#93;](<https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/#my-container-is-terminated>)

| Reason | What it means |
|---|---|
| `OOMKilled` | more memory than the limit [&#91;2&#93;](<https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/#my-container-is-terminated>) |

```yaml
resources:
  limits:
    memory: 512Mi
```

**L0 · read-only:** Read the logs of the last run.

```shell
kubectl logs <pod-name> --previous
```

**L1 · changes your workloads:** Start its Pods again.

```shell
kubectl rollout restart deployment/web -n shop
```

**Note:** Saved to your profile: cluster version 1.31 (`/forget profile` to undo)

**Sources**

- &#91;1&#93; [Pod Lifecycle › Container restarts](<https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/#container-restarts>)
- &#91;2&#93; [Resource Management › My container is terminated](<https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/#my-container-is-terminated>)

© 2026 The Kubernetes Authors | Documentation Distributed under CC BY 4.0 ([license](<https://creativecommons.org/licenses/by/4.0/>))
