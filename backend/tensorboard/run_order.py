"""Sort TensorBoard runs newest-first by start time without extra UI controls."""
from __future__ import annotations

import logging
import re
from types import MethodType

from tensorboard import plugin_util
from tensorboard.backend import http_util
from tensorboard.plugins.core import core_plugin
from werkzeug import wrappers

log = logging.getLogger(__name__)

# Patch rules for TensorBoard's Time Series runs table bundle (index.js):
# 1. Start with the Run column sorted descending (arrow pointing down = newest first).
# 2. Populate Run.startTime from the backend /data/runs position (newest -> highest).
# 3. Expose _runStartTime on each runs-table row item while keeping run name intact.
# 4. Compare _runStartTime when sorting by the "run" column so Run ↓/↑ toggles time order.
_JS_PATCH_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r'sortingInfo:\{name:"run",order:Mo\.ASCENDING\}'),
        'sortingInfo:{name:"run",order:Mo.DESCENDING}',
    ),
    (
        re.compile(
            r"fetchRuns\(n\)\{return this\.http\.get\(`/experiment/\$\{n\}/data/runs`\)"
            r"\.pipe\(q\(i=>i\.map\(o=>\(\{id:hye\(o,n\),name:o,startTime:0\}\)\)\)\)\}"
        ),
        "fetchRuns(n){return this.http.get(`/experiment/${n}/data/runs`)"
        ".pipe(q(i=>i.map((o,r)=>({id:hye(o,n),name:o,startTime:i.length-r}))))}",
    ),
    (
        re.compile(r"id:o\.run\.id,run:o\.run\.name,experimentName:o\.experimentName"),
        "id:o.run.id,run:o.run.name,_runStartTime:o.run.startTime,experimentName:o.experimentName",
    ),
    (
        re.compile(r"let s=o\[e\.name\],a=r\[e\.name\];"),
        'let s="run"===e.name?o._runStartTime:o[e.name],a="run"===e.name?r._runStartTime:r[e.name];',
    ),
)


@wrappers.Request.application
def _serve_runs_newest_first(plugin, request):
    ctx = plugin_util.context(request.environ)
    experiment = plugin_util.experiment_id(request.environ)
    runs = sorted(
        plugin._data_provider.list_runs(ctx, experiment_id=experiment),
        key=lambda run: (
            run.start_time is None,
            -(run.start_time) if run.start_time is not None else 0.0,
            run.run_name,
        ),
    )
    run_names = [run.run_name for run in runs]
    return http_util.Respond(request, run_names, "application/json")


class _NewestFirstCorePluginLoader(core_plugin.CorePluginLoader):
    """Loader returning a CorePlugin instance whose /data/runs is newest-first.

    TensorBoard checks ``type(plugin) is CorePlugin`` directly rather than
    ``isinstance``, so we patch the instance instead of subclassing CorePlugin.
    """

    def load(self, context):
        plugin = super().load(context)
        plugin._serve_runs = MethodType(_serve_runs_newest_first, plugin)
        return plugin


def newest_first_plugins(plugins: list) -> list:
    """Return a copy of TensorBoard's plugin list with CorePlugin sorting newest-first."""
    result = []
    for plugin in plugins:
        if isinstance(plugin, core_plugin.CorePluginLoader):
            result.append(
                _NewestFirstCorePluginLoader(
                    include_debug_info=getattr(plugin, "_include_debug_info", None)
                )
            )
        elif plugin is core_plugin.CorePluginLoader:
            result.append(_NewestFirstCorePluginLoader)
        else:
            result.append(plugin)
    return result


def patch_runs_time_sort(js_bytes: bytes) -> bytes:
    """Patch TensorBoard's index.js so the Run column sorts by time (newest first)."""
    text = js_bytes.decode("utf-8")
    updated = text
    for pattern, replacement in _JS_PATCH_RULES:
        updated, count = pattern.subn(replacement, updated)
        if count != 1:
            log.warning(
                "TensorBoard index.js run-sort patch skipped (expected 1 match, got %d for %s)",
                count,
                pattern.pattern,
            )
            return js_bytes
    return updated.encode("utf-8")
