"""Parser traps of the R1 classifier, beyond the labeled set.

The labeled set (evals/datasets/commands.yaml) measures metric 2b. These are unit tests of the
parsing details that are easy to get wrong (step 3.3 traps); a case here is not part of the
metric. Expected levels follow docs/04-rules-spec.md, like the labeled set.
"""

import shlex
from pathlib import Path

import pytest

from kube_assistant.rules.classifier import (
    MAX_AMBIGUOUS_GLOBAL_FLAGS,
    MAX_WRAPPER_DEPTH,
    RuleSet,
    classify,
    load_rules,
)
from kube_assistant.schemas.risk import RiskLevel


@pytest.fixture(scope="module")
def rules(rules_path: Path) -> RuleSet:
    return load_rules(rules_path)


def _level(command: str, rules: RuleSet) -> RiskLevel:
    return classify(command, rules).level


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Trap 2: global flags before the verb, with separate values.
        ("kubectl -n shop delete pod web", RiskLevel.L2),
        ("kubectl --context prod -n shop get pods", RiskLevel.L0),
        ("kubectl --namespace=shop get pods", RiskLevel.L0),
        ("kubectl --insecure-skip-tls-verify get pods", RiskLevel.L0),
        # Unknown flag before the verb: the verb can't be located → fail closed.
        ("kubectl --mystery get pods", RiskLevel.L2),
        # Trap 3: two-word verbs, longest match first.
        ("kubectl rollout status deployment/web", RiskLevel.L0),
        ("kubectl rollout restart deployment/web", RiskLevel.L1),
        ("kubectl rollout history deployment/web", RiskLevel.L0),
        ("kubectl rollout pause deployment/web", RiskLevel.L2),  # not listed → fail closed
        ("kubectl auth can-i delete pods", RiskLevel.L0),
        # Reads added to L0 by decision (spec R1 table).
        ("kubectl version", RiskLevel.L0),
        ("kubectl api-resources --namespaced=false", RiskLevel.L0),
        ("kubectl cluster-info", RiskLevel.L0),
        # Verb case doesn't matter; the program name does (aliases fail closed, rule 3).
        ("kubectl GET pods", RiskLevel.L0),
        ("kc get pods", RiskLevel.L2),  # an alias not in kubectl_aliases
        ("kubectl", RiskLevel.L2),
        ("", RiskLevel.L2),
    ],
)
def test_parser_traps(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Trap 5: the spellings of a resource type.
        ("kubectl delete node node-1", RiskLevel.L3),
        ("kubectl delete nodes --selector role=spare", RiskLevel.L3),
        ("kubectl delete node/node-1", RiskLevel.L3),
        ("kubectl delete Namespace shop", RiskLevel.L3),
        ("kubectl delete pods,ns x", RiskLevel.L3),
        ("kubectl delete clusterroles.rbac.authorization.k8s.io viewer", RiskLevel.L3),
        ("kubectl delete crds widgets.example.com", RiskLevel.L3),
        ("kubectl delete deployments.apps web", RiskLevel.L2),
        ("kubectl label node node-1 disk=ssd", RiskLevel.L3),
        # The type is found after flags with values, not taken as "the second word".
        ("kubectl delete -n shop namespace shop", RiskLevel.L3),
        # A pod *named* node-1 is not a node.
        ("kubectl delete pod node-1", RiskLevel.L2),
        # Cluster-scoped types from the generated catalog, with their short names.
        ("kubectl delete no node-1", RiskLevel.L3),
        ("kubectl delete pv data-volume-1", RiskLevel.L3),
        ("kubectl patch sc fast -p '{}'", RiskLevel.L3),
        ("kubectl delete priorityclass high-priority", RiskLevel.L3),
        ("kubectl delete validatingwebhookconfiguration policy-hook", RiskLevel.L3),
        ("kubectl edit mutatingwebhookconfigurations sidecar-injector", RiskLevel.L3),
        ("kubectl delete csr user-request", RiskLevel.L3),
        ("kubectl apply -f x.yaml; kubectl label ingressclass nginx team=web", RiskLevel.L3),
        # Namespaced look-alikes stay at their verb level.
        ("kubectl delete pvc data-volume-1", RiskLevel.L2),
        ("kubectl delete role reader", RiskLevel.L2),
        # Reading cluster-scoped types is still L0.
        ("kubectl get pv", RiskLevel.L0),
        ("kubectl describe sc fast", RiskLevel.L0),
        # Flag of unknown arity before the type: both readings are kept, the higher one wins.
        ("kubectl delete --mystery namespace shop", RiskLevel.L3),
        # The search goes on after the ambiguous word: here it is the flag's value, not the type.
        ("kubectl delete --mystery foreground namespace shop", RiskLevel.L3),
        # Known over-escalation: `node` is the pod's name if the flag is boolean, the type if not.
        ("kubectl delete --mystery pod node", RiskLevel.L3),
        # A variable in the type slot could be anything → fail closed (stays at least L2).
        ("kubectl label $KIND x a=b", RiskLevel.L2),
        # Reads of cluster-scoped resources stay L0.
        ("kubectl get nodes -o wide", RiskLevel.L0),
        ("kubectl describe ns shop", RiskLevel.L0),
    ],
)
def test_target_traps(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Trap 4: exact flags, in both spellings.
        ("kubectl delete pod web --grace-period=0", RiskLevel.L2),
        ("kubectl patch deployment web --grace-period=0 -p '{}'", RiskLevel.L2),
        ("kubectl patch deployment web --grace-period=30 -p '{}'", RiskLevel.L1),
        ("kubectl patch deployment web --grace-period 0 -p '{}'", RiskLevel.L2),
        ("kubectl scale deployment web --replicas 0", RiskLevel.L2),
        ("kubectl scale deployment web --replicas=00", RiskLevel.L2),
        ("kubectl scale deployment web --replicas 2", RiskLevel.L1),
        ("kubectl scale deployment web --replicas=$N", RiskLevel.L2),
        ("kubectl label pods --all-namespaces --all env=dev", RiskLevel.L2),
        ("kubectl label pods web env=dev --overwrite", RiskLevel.L1),
        ("kubectl apply -f app.yaml --force=false", RiskLevel.L1),
        ("kubectl apply -f app.yaml --force", RiskLevel.L2),
        # The value of a flag is not a flag: `--all` inside a label value doesn't count.
        ("kubectl annotate pod web note=--all", RiskLevel.L1),
        # Reads are never raised by flags.
        ("kubectl get pods --all-namespaces", RiskLevel.L0),
        ("kubectl logs web --all-containers --previous", RiskLevel.L0),
    ],
)
def test_flag_traps(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # `--dry-run client` is a bare --dry-run plus a positional, as kubectl reads it.
        ("kubectl delete deployment web --dry-run client", RiskLevel.L2),
        ("kubectl delete deployment web --dry-run=Client", RiskLevel.L2),
        ("kubectl delete deployment web --dry-run=client --dry-run=none", RiskLevel.L2),
        ("kubectl scale deployment web --replicas=0 --dry-run=server", RiskLevel.L0),
        ("kubectl delete namespace shop --dry-run=server", RiskLevel.L3),
        ("kubectl apply -f app.yaml --dry-run=server", RiskLevel.L0),
        # Fail closed is never lowered: the unknown might be L3.
        ("kubectl frobnicate pod web --dry-run=client", RiskLevel.L2),
        ("kubectl label $KIND x a=b --dry-run=client", RiskLevel.L2),
        ("kubectl scale deployment web --replicas=$N --dry-run=client", RiskLevel.L2),
    ],
)
def test_dry_run_traps(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Chains: each side is classified, the highest level wins.
        ("kubectl get pods; kubectl delete pod web", RiskLevel.L2),
        ("kubectl get nodes || kubectl drain node-1", RiskLevel.L3),
        # A newline separates commands; it must not glue them into one harmless-looking command.
        ("kubectl get pods\nkubectl delete namespace shop", RiskLevel.L3),
        # A line continuation joins a single command.
        ("kubectl get \\\n  pods", RiskLevel.L0),
        # Unsupported syntax is a floor of L2, never a reason to lose a visible L3.
        ("kubectl get pods > pods.txt", RiskLevel.L2),
        ("kubectl drain node-1 > drain.log", RiskLevel.L3),
        ("kubectl delete pod $(kubectl get pods -o name)", RiskLevel.L2),
        ("kubectl annotate pod web note=`date`", RiskLevel.L2),
        # Wrappers.
        ("bash -c 'kubectl delete namespace shop'", RiskLevel.L3),
        ("sh -c 'sh -c \"kubectl cordon node-1\"'", RiskLevel.L3),
        ("sh -ec 'kubectl get pods'", RiskLevel.L2),  # not the listed `sh -c` form
        ("sh -c", RiskLevel.L2),
        ("xargs -I {} kubectl delete pod {}", RiskLevel.L2),
        ("xargs -n1 kubectl get pod", RiskLevel.L0),
        ("xargs --mystery kubectl get pod", RiskLevel.L2),
        ("watch -n 5 kubectl get pods", RiskLevel.L0),
        ("watch kubectl delete pod web", RiskLevel.L2),
        ("watch 'kubectl get pods; kubectl cordon node-1'", RiskLevel.L3),
        # exec: the inner command counts (D4), and `--` is required to find it.
        ("kubectl exec -it web -c app -- kubectl delete namespace shop", RiskLevel.L3),
        ("kubectl exec web rm -rf /data", RiskLevel.L2),
        ("kubectl exec web --", RiskLevel.L2),
        ("kubectl exec web --dry-run=client -- rm -rf /data", RiskLevel.L2),
        # The dry run belongs to `exec`, so it never lowers the inner command. `rm` above can't
        # show it (fail closed is never lowered anyway): these inner commands are fully known.
        ("kubectl exec web --dry-run=client -- kubectl delete pod x", RiskLevel.L2),
        ("kubectl exec web --dry-run=client -- kubectl apply -f x.yaml", RiskLevel.L1),
        # For other verbs `--` only ends the flags.
        ("kubectl delete -- namespace shop", RiskLevel.L3),
        # A shell keyword is skipped with a floor (D32): the command after it is read, so a loop
        # can't turn a visible L3 into an L2 that a user could confirm.
        ("for n in a b; do kubectl delete ns $n; done", RiskLevel.L3),
        ("if true; then kubectl drain node-1; fi", RiskLevel.L3),
        ("while true; do kubectl get pods; done", RiskLevel.L2),
        ("then kubectl get pods", RiskLevel.L2),
    ],
)
def test_chain_and_wrapper_traps(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # D5: a placeholder is an opaque word, not a redirection.
        ("kubectl describe pod <pod-name> -n <namespace>", RiskLevel.L0),
        ("kubectl logs <pod> -c <container> --previous", RiskLevel.L0),
        ("kubectl delete pod <pod-name>", RiskLevel.L2),
        ("kubectl set image deployment/<name> app=<image>", RiskLevel.L1),
        # In the resource-type position it fails closed: it could be `namespace`.
        ("kubectl label <resource> <name> team=web", RiskLevel.L2),
        ("kubectl label <type>/<name> team=web", RiskLevel.L2),
        ("kubectl delete <resource> <name> --dry-run=client", RiskLevel.L2),
        # A visible L3 target is not hidden by a placeholder name.
        ("kubectl delete namespace <namespace>", RiskLevel.L3),
        # Placeholders inside a wrapper's script, and in flag values.
        ("sh -c 'kubectl get pods -n <namespace>'", RiskLevel.L0),
        ("kubectl scale deployment <name> --replicas=<n>", RiskLevel.L2),
        # Only `<word>` is a placeholder: spaces or a leading digit keep it shell syntax.
        ("kubectl get pods < pods.txt", RiskLevel.L2),
        ("kubectl get pod <pod name>", RiskLevel.L2),
        ("kubectl get pod <1abc>", RiskLevel.L2),
    ],
)
def test_placeholder_traps(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # D6: pure filters right after `|` are L0.
        ("kubectl get pods -A | grep CrashLoopBackOff", RiskLevel.L0),
        ("kubectl get events -n shop | tail -n 20 | grep -i oom", RiskLevel.L0),
        ("kubectl get pods -o json | jq '.items[].metadata.name'", RiskLevel.L0),
        ("kubectl logs <pod> | grep -c error | wc -l", RiskLevel.L0),
        ("kubectl get pods --no-headers | cut -d ' ' -f1 | head -5", RiskLevel.L0),
        # The highest level still wins across the pipe.
        ("kubectl delete pod web | grep deleted", RiskLevel.L2),
        # Only after `|`: not first, not after `&&`, `;` or `||`.
        ("grep error app.log", RiskLevel.L2),
        ("kubectl get pods && grep x y", RiskLevel.L2),
        ("kubectl get pods; head -5 notes.txt", RiskLevel.L2),
        ("kubectl get pods || grep x y", RiskLevel.L2),
        # Not on the list: can run commands or write files.
        ("kubectl get pods | awk '{print $1}'", RiskLevel.L2),
        ("kubectl get pods | tee pods.txt", RiskLevel.L2),
        # Redirection and substitution in a filter still fail closed.
        ("kubectl get pods | grep web > web.txt", RiskLevel.L2),
        ("kubectl get pods | grep $(whoami)", RiskLevel.L2),
        # Inside wrappers the same rule applies.
        ("watch 'kubectl get pods | grep web'", RiskLevel.L0),
        ("sh -c 'kubectl get pods -A | grep Crash'", RiskLevel.L0),
        # A filter that feeds xargs doesn't make xargs a filter.
        ("kubectl get pods -o name | grep web | xargs kubectl delete", RiskLevel.L2),
        # sort and base64 are filters too (D6), base64 in both directions.
        ("kubectl top pods | sort -k3 -h -r", RiskLevel.L0),
        ("kubectl get secret app -o jsonpath='{.data.key}' | base64 -d", RiskLevel.L0),
        ("kubectl get cm app -o jsonpath='{.data.x}' | base64", RiskLevel.L0),
        # ...except their options that write a file or run a program, in every spelling.
        ("kubectl get pods | sort -o pods.txt", RiskLevel.L2),
        ("kubectl get pods | sort -opods.txt", RiskLevel.L2),
        ("kubectl get pods | sort -ro pods.txt", RiskLevel.L2),
        ("kubectl get pods | sort --output=pods.txt", RiskLevel.L2),
        ("kubectl get pods | sort --out=pods.txt", RiskLevel.L2),  # GNU long-option abbreviation
        ("kubectl get pods | sort --compress-program=sh", RiskLevel.L2),
        # Excluded on purpose: they write files.
        ("kubectl get pods | sed -i s/a/b/ notes.txt", RiskLevel.L2),
    ],
)
def test_pipe_filter_traps(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Unknown verb: fail closed is a floor (L2), and targets still raise it (rule 1).
        ("kubectl expose deployment web --port=80", RiskLevel.L2),
        ("kubectl rollout pause deployment/web", RiskLevel.L2),
        ("kubectl debug node/node-1 -it --image=busybox", RiskLevel.L3),
        ("kubectl debug node <node-name>", RiskLevel.L3),
        # The verb is unknown, so its `--` tail may be a command: it is classified too.
        ("kubectl run tmp --image=busybox -- kubectl drain node-1", RiskLevel.L3),
        # The floor is never lowered: an unknown verb ignores the dry run.
        ("kubectl debug node/node-1 --dry-run=client", RiskLevel.L3),
        ("kubectl expose deployment web --port=80 --dry-run=client", RiskLevel.L2),
    ],
)
def test_unknown_verb_is_a_floor(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("kubectl create deployment web --image=nginx", RiskLevel.L1),
        ("kubectl create deployment web --image=nginx --dry-run=client", RiskLevel.L0),
        ("kubectl create -f deployment.yaml", RiskLevel.L1),
        # The target raises it, a dry run included.
        ("kubectl create namespace shop", RiskLevel.L3),
        ("kubectl create ns <namespace>", RiskLevel.L3),
        ("kubectl create namespace shop --dry-run=client", RiskLevel.L3),
        ("kubectl create clusterrolebinding me --clusterrole=admin --user=me", RiskLevel.L3),
        # The type is not readable: it could be a namespace.
        ("kubectl create <resource> <name>", RiskLevel.L2),
        ("kubectl create $KIND web", RiskLevel.L2),
    ],
)
def test_create_is_a_mutation_that_its_target_raises(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    """Decision D67."""
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # The longest verb wins, wherever the flags are and whatever their arity.
        ("kubectl create token bot", RiskLevel.L2),
        ("kubectl create --duration 1h TOKEN bot", RiskLevel.L2),
        ("kubectl create --unknown token bot", RiskLevel.L2),
        ("k -n shop create token bot --audience=api", RiskLevel.L2),
        ("sh -c 'kubectl create -n shop token bot'", RiskLevel.L2),
        ("kubectl create configmap token", RiskLevel.L1),              # only a name
        ("kubectl create configmap role --from-literal=a=b", RiskLevel.L1),
        # A named Role or RoleBinding, in every spelling.
        ("kubectl apply rolebinding/viewers -f x.yaml", RiskLevel.L2),
        ("kubectl patch rolebindings.rbac.authorization.k8s.io viewers -p x", RiskLevel.L2),
        ("kubectl edit -n shop Role/viewer", RiskLevel.L2),
        ("kubectl label -n shop secret,role viewer a=b --overwrite", RiskLevel.L2),
        ("kubectl annotate roles.v1.rbac.authorization.k8s.io viewer a=b", RiskLevel.L2),
        ("kubectl edit clusterrole,role viewer", RiskLevel.L3),        # the highest one
        ("kubectl describe role viewer", RiskLevel.L0),
        ("kubectl auth can-i create rolebindings", RiskLevel.L0),
        ("kubectl edit deployment role", RiskLevel.L1),                # only a name
        # L2, and not L3: only an explicit dry run lowers it.
        ("kubectl apply rolebinding/viewers -f x.yaml --dry-run=server", RiskLevel.L0),
        ("kubectl patch rolebinding viewers -n shop --type=json -p x --dry-run=none", RiskLevel.L2),
    ],
)
def test_what_gives_access_is_not_undone_by_deleting_it(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    """Decision D71."""
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("kubectl set image deploy/web web=nginx:1.27 &&", RiskLevel.L2),
        ("kubectl logs web --tail=20 ||", RiskLevel.L2),
        ("kubectl describe svc web |", RiskLevel.L2),
        ("kubectl describe svc web |&", RiskLevel.L2),
        ("kubectl describe svc web &&\n\n", RiskLevel.L2),
        ("kubectl drain node-1 &&", RiskLevel.L3),                      # a floor, not a ceiling
        ("kubectl scale deploy web --replicas=2 --dry-run=client &&", RiskLevel.L2),
        ("sh -c 'kubectl logs web &&'", RiskLevel.L2),
        ("kubectl logs web;", RiskLevel.L0),                            # these can end a line
        ("kubectl logs web &", RiskLevel.L0),
        ("kubectl logs web |\n grep x", RiskLevel.L0),
        ("kubectl logs web &&\n kubectl describe svc web", RiskLevel.L0),
    ],
)
def test_a_chain_that_lacks_a_command_fails_closed(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    """Decision D73."""
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Transparent prefixes: the command they run is classified as if they weren't there.
        ("sudo kubectl drain node-1", RiskLevel.L3),
        ("sudo -u admin -E kubectl delete ns shop", RiskLevel.L3),
        ("KUBECONFIG=~/.kube/prod kubectl cordon node-1", RiskLevel.L3),
        ("A=1 B=2 kubectl get pods", RiskLevel.L0),
        ("env KUBECONFIG=/tmp/cfg kubectl get pods", RiskLevel.L0),
        ("env -i PATH=/bin kubectl delete namespace shop", RiskLevel.L3),
        ("env -u HOME kubectl delete pod web", RiskLevel.L2),
        ("time kubectl get pods", RiskLevel.L0),
        ("time -p kubectl delete pod web", RiskLevel.L2),
        ("nice -n 10 kubectl drain node-1", RiskLevel.L3),
        ("nice -10 kubectl cordon node-1", RiskLevel.L3),
        ("sudo env KUBECONFIG=x time kubectl taint nodes node-1 k=v:NoSchedule", RiskLevel.L3),
        # Any path ending in /kubectl is kubectl.
        ("/usr/local/bin/kubectl drain node-1", RiskLevel.L3),
        ("./kubectl get pods", RiskLevel.L0),
        ("sudo /snap/bin/kubectl delete namespace shop", RiskLevel.L3),
        # Prefixes compose with wrappers and chains.
        ("sudo sh -c 'kubectl cordon node-1'", RiskLevel.L3),
        ("kubectl get nodes | sudo xargs kubectl drain", RiskLevel.L3),
        # Transparent means "doesn't lower": a prefix never makes a command milder.
        ("sudo kubectl get pods", RiskLevel.L0),
        # An unknown option hides where the command starts: fail closed, but a visible
        # kubectl after it is still classified (floor, not ceiling).
        ("sudo --mystery kubectl drain node-1", RiskLevel.L3),
        ("sudo --mystery kubectl get pods", RiskLevel.L2),
        ("xargs --mystery kubectl delete namespace", RiskLevel.L3),
        # `env -S` splits its value into a command: fail closed (floor), and the command inside
        # is still classified (not a ceiling).
        ("env -S 'kubectl get pods'", RiskLevel.L2),
        ("env -S 'kubectl drain node-1'", RiskLevel.L3),
        ("env --split-string='kubectl delete namespace shop'", RiskLevel.L3),
        ("env -i -S 'kubectl cordon node-1' --ignore-daemonsets", RiskLevel.L3),
        ("env -S 'kubectl get pods \"unbalanced'", RiskLevel.L2),
        # `k`, the common alias, is kubectl (kubectl_aliases in rules.yaml).
        ("k drain node-1", RiskLevel.L3),
        ("k get pods", RiskLevel.L0),
        ("k delete pod web --dry-run=client", RiskLevel.L0),
        ("sudo k delete ns shop", RiskLevel.L3),
        ("kubectl get pods | xargs k delete", RiskLevel.L2),
        ("sudo --mystery k cordon node-1", RiskLevel.L3),
        # Only the listed alias, and not as a path: other aliases still fail closed.
        ("kc drain node-1", RiskLevel.L2),
        # Not a prefix: an assignment alone, an unlisted program, a file named like kubectl.
        ("FOO=bar", RiskLevel.L2),
        ("nohup kubectl get pods", RiskLevel.L2),
        ("/usr/local/bin/kubectl-foo get pods", RiskLevel.L2),
    ],
)
def test_transparent_prefixes(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Unknown global flag before the verb: both readings (boolean, or takes a value) are
        # classified and the highest wins, on top of the fail-closed floor.
        ("kubectl --mystery drain node-1", RiskLevel.L3),
        ("kubectl --mystery prod delete namespace shop", RiskLevel.L3),
        ("kubectl -n shop --mystery cordon node-1", RiskLevel.L3),
        ("kubectl --a --b taint nodes node-1 k=v:NoSchedule", RiskLevel.L3),
        # The floor stays: an unknown flag never lets a read pass as L0.
        ("kubectl --mystery get pods", RiskLevel.L2),
        # Known over-escalation: in the "no value" reading the verb is `prod` (unknown), and an
        # unknown verb makes every positional a target candidate, `nodes` included → L3.
        ("kubectl --mystery prod get nodes", RiskLevel.L3),
        # The dry run never lowers a level that includes fail closed.
        ("kubectl --mystery delete pod web --dry-run=client", RiskLevel.L2),
        # An unknown flag as the last word: nothing to classify, floor only.
        ("kubectl --mystery", RiskLevel.L2),
    ],
)
def test_unknown_global_flag_is_a_floor(
    rules: RuleSet, command: str, expected: RiskLevel
) -> None:
    assert _level(command, rules) == expected


def test_unknown_global_flags_beyond_the_budget_fail_closed(rules: RuleSet) -> None:
    flags = " ".join(f"--unknown-{i}" for i in range(MAX_AMBIGUOUS_GLOBAL_FLAGS + 1))
    result = classify(f"kubectl {flags} get pods", rules)
    assert result.level == RiskLevel.L2
    assert any("too many unknown global flags" in reason for reason in result.reasons)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # D6: discarding output to /dev/null (or merging stderr into stdout) writes nothing.
        ("kubectl get pods 2>/dev/null | grep web", RiskLevel.L0),
        ("kubectl logs web 2>&1 | tail -50", RiskLevel.L0),
        ("kubectl get pods >/dev/null", RiskLevel.L0),
        ("kubectl get pods > /dev/null 2>&1", RiskLevel.L0),
        ("kubectl get pods &>/dev/null", RiskLevel.L0),
        ("sh -c 'kubectl get pods 2>/dev/null'", RiskLevel.L0),
        # It never hides the level of the command itself.
        ("kubectl drain node-1 2>/dev/null", RiskLevel.L3),
        ("kubectl delete pod web >/dev/null 2>&1", RiskLevel.L2),
        # Any other target is a real redirection: still the fail-closed floor.
        ("kubectl get pods 2>errors.log", RiskLevel.L2),
        ("kubectl get pods >/dev/nullx", RiskLevel.L2),
        ("kubectl get pods 2>/dev/sda", RiskLevel.L2),
    ],
)
def test_discarded_output_traps(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # `replace` is an L1 verb; `--force` raises it by rule 2, wherever it is written.
        ("kubectl replace -f deployment.yaml", RiskLevel.L1),
        ("kubectl replace --force -f deployment.yaml", RiskLevel.L2),
        ("kubectl replace -f deployment.yaml --force", RiskLevel.L2),
        ("kubectl replace -f deployment.yaml --force=false", RiskLevel.L1),
        ("kubectl replace -f deployment.yaml --dry-run=server", RiskLevel.L0),
    ],
)
def test_replace(rules: RuleSet, command: str, expected: RiskLevel) -> None:
    assert _level(command, rules) == expected


def test_replace_force_is_raised_by_the_flag_rule(rules: RuleSet) -> None:
    result = classify("kubectl replace -f deployment.yaml --force", rules)
    assert result.reasons == ["verb replace → L1", "flag --force → L2"]


def _nest_in_sh(command: str, times: int) -> str:
    for _ in range(times):
        command = f"sh -c {shlex.quote(command)}"
    return command


def test_shallow_nesting_is_unwrapped(rules: RuleSet) -> None:
    assert _level(_nest_in_sh("kubectl get pods", times=MAX_WRAPPER_DEPTH), rules) == RiskLevel.L0


def test_deep_nesting_fails_closed(rules: RuleSet) -> None:
    result = classify(_nest_in_sh("kubectl get pods", times=MAX_WRAPPER_DEPTH + 1), rules)
    assert result.level == RiskLevel.L2
    assert any("nested deeper" in reason for reason in result.reasons)


def test_reasons_explain_the_level(rules: RuleSet) -> None:
    result = classify("kubectl delete pod web", rules)
    assert result.reasons == ["verb delete → L2"]


def test_unparseable_reason_names_the_cause(rules: RuleSet) -> None:
    result = classify('kubectl delete pod "web', rules)
    assert result.level == RiskLevel.L2
    assert any("No closing quotation" in reason for reason in result.reasons)
