---
title: Notes Demo
content_type: concept
---

## Callouts

{{< note >}}
Pods are **ephemeral**.

A second paragraph.
{{< /note >}}

{{< caution >}}
Deleting a namespace deletes everything in it.
{{< /caution >}}

{{< warning >}}
This is a warning.
{{< /warning >}}

{{< alert color="info" title="Note" >}}
An alert with a title.
{{< /alert >}}

## Tabs

{{< tabs name="demo_tabs" >}}
{{% tab name="AWS" %}}
Use an NLB.
{{% /tab %}}
{{% tab name="GCP" %}}
Use an internal LB.
{{% /tab %}}
{{< /tabs >}}
