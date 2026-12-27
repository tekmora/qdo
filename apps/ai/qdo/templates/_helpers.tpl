{{/*
Lane identity (ADR-0061): one QDO arbiter per GPU node. The default keeps the
canonical single-lane resource names (qdo).
*/}}
{{- define "qdo.instanceName" -}}
{{- default "qdo" .Values.instance -}}
{{- end -}}

{{/*
This instance's own lane name, DERIVED from the pool lane whose nodeScope is
the node this arbiter runs beside — never a second topology list. Empty when
the node carries no pooled lane, which leaves the admit publisher off (the
consumer then admits every leg).
*/}}
{{- define "qdo.laneName" -}}
{{- $pool := default (dict) .Values.controller.pool -}}
{{- $scope := .Values.controller.vram.nodeScope -}}
{{- $name := "" -}}
{{- range $lane := default (list) $pool.lanes -}}
{{- if and $lane.nodeScope $scope (eq $lane.nodeScope $scope) -}}
{{- $name = $lane.name -}}
{{- end -}}
{{- end -}}
{{- $name -}}
{{- end -}}

{{/*
Pool view (ADR-0062): every device in the fleet with the source it is MEASURED
through, so one instance can compute cross-device fit. Lane names must be unique
and each entry is a device — never a model assignment. `source` decides which
fields are required: prometheus-xe needs a nodeScope (in-cluster xe card),
http-ollama / http-lmstudio need a baseUrl (off-cluster device, no xe exporter),
http-lane-report needs a laneReport URL (the host's own lane reporter).
*/}}
{{- define "qdo.poolLanes" -}}
{{- $pool := default (dict) .Values.controller.pool -}}
{{- $lanes := list -}}
{{- $seen := dict -}}
{{- range $index, $lane := default (list) $pool.lanes -}}
{{- if not $lane.name -}}
{{- fail (printf "controller.pool.lanes[%d] needs a name" $index) -}}
{{- end -}}
{{- if hasKey $seen $lane.name -}}
{{- fail (printf "controller.pool.lanes contains duplicate lane %s" $lane.name) -}}
{{- end -}}
{{- $_ := set $seen $lane.name true -}}
{{- $source := default "prometheus-xe" $lane.source -}}
{{- if eq $source "prometheus-xe" -}}
{{- if not $lane.nodeScope -}}
{{- fail (printf "controller.pool.lanes[%d] source prometheus-xe needs a nodeScope" $index) -}}
{{- end -}}
{{- $lanes = append $lanes (dict
      "name" $lane.name
      "source" $source
      "usedQuery" (tpl $pool.usedQuery (dict "lane" $lane))
      "capacityQuery" (tpl $pool.capacityQuery (dict "lane" $lane))) -}}
{{- else if or (eq $source "http-ollama") (eq $source "http-lmstudio") -}}
{{- if not $lane.baseUrl -}}
{{- fail (printf "controller.pool.lanes[%d] source %s needs a baseUrl" $index $source) -}}
{{- end -}}
{{- $entry := dict "name" $lane.name "source" $source "baseUrl" $lane.baseUrl -}}
{{- if $lane.tokenSecret -}}
{{- if ne $source "http-lmstudio" -}}
{{- fail (printf "controller.pool.lanes[%d] tokenSecret is only read by source http-lmstudio" $index) -}}
{{- end -}}
{{- if not (regexMatch "^[a-z0-9]([-a-z0-9]{0,40}[a-z0-9])?$" $lane.name) -}}
{{- fail (printf "controller.pool.lanes[%d] with a tokenSecret needs a lowercase DNS-label name of at most 42 characters" $index) -}}
{{- end -}}
{{- $_ := set $entry "tokenFile" (include "qdo.poolTokenFile" $lane) -}}
{{- end -}}
{{- $lanes = append $lanes $entry -}}
{{- else if eq $source "http-lane-report" -}}
{{- if not $lane.laneReport -}}
{{- fail (printf "controller.pool.lanes[%d] (%s) source http-lane-report needs a laneReport URL" $index $lane.name) -}}
{{- end -}}
{{- if $lane.tokenSecret -}}
{{- fail (printf "controller.pool.lanes[%d] tokenSecret is only read by source http-lmstudio" $index) -}}
{{- end -}}
{{- $lanes = append $lanes (dict "name" $lane.name "source" $source "laneReport" $lane.laneReport) -}}
{{- else if eq $source "none" -}}
{{- $lanes = append $lanes (dict "name" $lane.name "source" $source) -}}
{{- else -}}
{{- fail (printf "controller.pool.lanes[%d] has unknown source %s" $index $source) -}}
{{- end -}}
{{- end -}}
{{- toJson $lanes -}}
{{- end -}}

{{/*
Mount path of a pool lane's API token. The Secret volume is optional, so a
missing Secret leaves the file absent and the device answers 401 (lane
unreachable) instead of blocking the pod start.
*/}}
{{- define "qdo.poolTokenFile" -}}
/var/run/secrets/qdo-pool/{{ .name }}/token
{{- end -}}
