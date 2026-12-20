// Steering Anatomy Live Resident Capture modal extracted from
// applets/anatomy/index.js.

import { createSheetDialog } from '../../core/ui/dialog.js';
import { request } from '../../js/api.js';
import { createEl } from '../../js/utils.js';

export function wireCaptureDialog({ ctx, ref, refreshRuns }) {
  const s = ctx.state;
    const captureDlg = ref('capture-dialog');
    const captureForm = ref('capture-form');
    const captureModelSel = ref('capture-model');
    const capturePromptEl = ref('capture-prompt');
    const captureContrastEl = ref('capture-contrast');
    const captureMaxTokSel = ref('capture-max-tokens');
    const captureThinkWrap = ref('capture-thinking-wrap');
    const captureThinkSel = ref('capture-thinking');
    const captureEffortWrap = ref('capture-effort-wrap');
    const captureEffortSel = ref('capture-effort');
    const captureTitleEl = ref('capture-title');
    const captureResidencyEl = ref('capture-residency');
    const captureStatusEl = ref('capture-status');
    const captureSubmitBtn = ref('capture-submit');
    const captureCancelBtn = ref('capture-cancel');

    let captureAbort = null;
    let captureModels = [];
    let captureGpuBusy = false;

    ctx.onTeardown(() => {
      captureAbort?.abort();
      captureAbort = null;
      ctx.shell.setBusy(false);
    });

    function setCaptureStatus(text, tone = '') {
      captureStatusEl.textContent = text;
      captureStatusEl.className = tone ? `capture-status capture-status--${tone}` : 'capture-status';
    }

    function renderResidencyBanner() {
      if (!captureModels.length) {
        captureResidencyEl.className = 'capture-residency capture-residency--warn';
        captureResidencyEl.replaceChildren(
          document.createTextNode('No generative MLX model is currently loaded. Live capture never cold-loads weights — '),
          createEl('a', { href: '#/models', 'data-ref': 'capture-open-models' }, ['open Models']),
          document.createTextNode(' or load one in Chat first.'),
        );
        const link = captureResidencyEl.querySelector('[data-ref="capture-open-models"]');
        link?.addEventListener('click', () => {
          if (captureDlg.open && !captureAbort) captureDlg.close('navigate');
        });
        return;
      }

      const selected = captureModels.find((m) => m.id === captureModelSel.value) || captureModels[0];
      const isQwen4 = selected.architecture === 'qwen4_full';
      const modeDesc = isQwen4
        ? 'Full Qwen4 trace: L1 PLE, 4-stream GR, MoE routers, shared neurons, entropy'
        : 'Generic MLX trace: CoT phases, entropy, top-1 margin, top-5 logits';

      captureResidencyEl.className = captureGpuBusy
        ? 'capture-residency capture-residency--warn'
        : 'capture-residency capture-residency--ready';
      captureResidencyEl.replaceChildren(
        createEl('span', {}, [modeDesc]),
        createEl(
          'span',
          { class: `anatomy-pill ${captureGpuBusy ? 'anatomy-pill--warn' : 'anatomy-pill--good'}` },
          [captureGpuBusy ? 'GPU busy' : (isQwen4 ? 'qwen4_full' : 'mlx_generic')],
        ),
      );
    }

    function syncCaptureModelOptions() {
      const selected = captureModels.find((m) => m.id === captureModelSel.value) || captureModels[0] || null;
      const canThink = Boolean(selected?.thinking_capable);
      const thinkDef = selected?.enable_thinking_default;
      const autoThinkLabel = thinkDef === true
        ? 'Auto (on)'
        : thinkDef === false
          ? 'Auto (off)'
          : 'Auto (model default)';
      const autoOpt = captureThinkSel.querySelector('option[value=""]');
      if (autoOpt) autoOpt.textContent = autoThinkLabel;
      captureThinkWrap.hidden = !canThink;
      if (!canThink) captureThinkSel.value = '';

      const efforts = selected?.reasoning_effort_values || [];
      if (efforts.length) {
        const effDef = selected?.reasoning_effort_default;
        const autoEff = effDef ? `Auto (${effDef})` : 'Auto (model default)';
        captureEffortSel.replaceChildren(createEl('option', { value: '' }, [autoEff]));
        for (const v of efforts) {
          captureEffortSel.append(createEl('option', { value: v }, [v]));
        }
        captureEffortWrap.hidden = false;
      } else {
        captureEffortSel.replaceChildren();
        captureEffortWrap.hidden = true;
      }
      renderResidencyBanner();
    }

    function setCaptureRunning(running) {
      captureModelSel.disabled = running || !captureModels.length;
      for (const el of [
        capturePromptEl,
        captureContrastEl,
        captureMaxTokSel,
        captureThinkSel,
        captureEffortSel,
        captureTitleEl,
      ]) {
        el.disabled = running;
      }
      captureSubmitBtn.disabled = running || !captureModels.length;
      captureSubmitBtn.textContent = running ? 'Capturing…' : 'Run Capture';
      captureCancelBtn.textContent = running ? 'Stop Capture' : 'Cancel';
      ctx.shell.setBusy(running, running ? 'capturing anatomy' : '');
    }

    async function refreshCaptureStatus() {
      captureResidencyEl.className = 'capture-residency';
      captureResidencyEl.textContent = 'Checking resident MLX models…';
      captureSubmitBtn.disabled = true;
      captureModelSel.disabled = true;

      try {
        const data = await request('GET', '/api/applets/anatomy/status', undefined, { signal: ctx.signal });
        if (!ctx.alive) return;
        captureModels = Array.isArray(data.resident_mlx_models) ? data.resident_mlx_models : [];
        captureGpuBusy = Boolean(data.gpu_busy);

        const prev = captureModelSel.value;
        captureModelSel.replaceChildren();
        if (!captureModels.length) {
          captureModelSel.append(createEl('option', { value: '' }, ['No resident MLX model loaded']));
          captureModelSel.disabled = true;
          captureThinkWrap.hidden = true;
          captureThinkSel.value = '';
          captureEffortWrap.hidden = true;
          captureSubmitBtn.disabled = true;
          renderResidencyBanner();
          return;
        }

        for (const m of captureModels) {
          const suffix = m.architecture === 'qwen4_full' ? ' (Qwen4 full)' : ' (MLX)';
          captureModelSel.append(createEl('option', { value: m.id }, [`${m.id}${suffix}`]));
        }
        if (prev && captureModels.some((m) => m.id === prev)) {
          captureModelSel.value = prev;
        }
        setCaptureRunning(Boolean(captureAbort));
        syncCaptureModelOptions();
      } catch (err) {
        if (!ctx.alive) return;
        captureModels = [];
        captureResidencyEl.className = 'capture-residency capture-residency--warn';
        captureResidencyEl.textContent = `Status check failed: ${err.message}`;
        captureSubmitBtn.disabled = true;
      }
    }

    const captureDlgHandle = createSheetDialog({
      element: captureDlg,
      closedby: 'closerequest',
      signal: ctx.signal,
      onCancel: (e) => {
        if (captureAbort) {
          e.preventDefault();
          captureAbort.abort();
          setCaptureStatus('Cancelling capture…');
        }
      },
    });

    function openCaptureDialog({ prefillPrompt = '' } = {}) {
      if (prefillPrompt) {
        capturePromptEl.value = prefillPrompt;
      }
      setCaptureStatus('');
      captureDlgHandle.show();
      refreshCaptureStatus();
    }

    function cancelOrCloseCapture() {
      if (captureAbort) {
        captureAbort.abort();
        setCaptureStatus('Cancelling capture…');
        return;
      }
      captureDlgHandle.close('cancel');
    }

    ref('btn-live-capture').addEventListener('click', () => openCaptureDialog());
    ref('capture-close-x').addEventListener('click', cancelOrCloseCapture);
    captureCancelBtn.addEventListener('click', cancelOrCloseCapture);
    captureModelSel.addEventListener('change', syncCaptureModelOptions);

    captureForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      if (captureAbort || !captureModels.length) return;
      const promptText = capturePromptEl.value.trim();
      if (!promptText) {
        setCaptureStatus('Enter a prompt to capture.', 'error');
        capturePromptEl.focus();
        return;
      }

      const contrastText = captureContrastEl.value.trim();
      const titleText = captureTitleEl.value.trim();
      const thinkVal = captureThinkWrap.hidden ? '' : captureThinkSel.value;
      const effortVal = captureEffortWrap.hidden ? '' : captureEffortSel.value;
      const body = {
        prompt: promptText,
        contrast_prompt: contrastText || null,
        model_id: captureModelSel.value || null,
        title: titleText || null,
        max_tokens: Number(captureMaxTokSel.value),
        enable_thinking: thinkVal === '' ? null : thinkVal === 'on',
        reasoning_effort: effortVal || null,
      };

      const ctrl = new AbortController();
      captureAbort = ctrl;
      const onParentAbort = () => ctrl.abort();
      ctx.signal.addEventListener('abort', onParentAbort, { once: true });

      setCaptureRunning(true);
      setCaptureStatus('Running greedy rollout and trace on resident MLX model…');

      try {
        const data = await request('POST', '/api/applets/anatomy/capture', body, {
          signal: ctrl.signal,
        });
        if (!ctx.alive) return;

        captureTitleEl.value = '';
        setCaptureStatus(`Captured ${data.run_id} (${data.elapsed_s ?? '?'}s).`, 'good');
        if (captureDlg.open) captureDlg.close('captured');
        try {
          await refreshRuns({
            intent: {
              run: data.run_id,
              metric: data.mode === 'qwen4_full' ? 'ple_gate' : 'entropy',
            },
          });
        } catch (refreshErr) {
          if (!ctx.alive || refreshErr?.name === 'AbortError') return;
          ref('status-pill').textContent = `Refresh error: ${refreshErr?.message || 'Failed to reload captures'}`;
          ref('status-pill').className = 'anatomy-pill anatomy-pill--bad';
        }
      } catch (err) {
        if (!ctx.alive) return;
        if (err?.name === 'AbortError') {
          setCaptureStatus('Capture cancelled.', 'error');
        } else {
          setCaptureStatus(err?.message || 'Capture failed.', 'error');
          if (err?.status === 409 || err?.status === 503) {
            refreshCaptureStatus();
          }
        }
      } finally {
        ctx.signal.removeEventListener('abort', onParentAbort);
        if (captureAbort === ctrl) captureAbort = null;
        if (ctx.alive) setCaptureRunning(false);
        else ctx.shell.setBusy(false);
      }
    });


  return { openCaptureDialog };
}
