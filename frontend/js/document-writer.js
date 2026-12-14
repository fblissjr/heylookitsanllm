// The per-document write path, shared by chat (conversations) and notebook
// (notebooks). One implementation, one place to fix.
//
// Chat and notebook each carried their own copy of this, byte-identical apart
// from which api function they called -- and notebook's said "same shape as
// chat's putSystemPrompt" in a comment, which is the tell. What the copies
// were duplicating is not boilerplate: it is the keepalive ordering rule
// below, an invariant that was hand-maintained in two files.

export function createDocumentWriter({ update, onError }) {
  // The PUT chain, owned here rather than parked on a page's state object.
  // Serialising writes is what stops an older value landing after a newer one.
  let chain = null;
  let seq = 0;
  const keepaliveSeqByDoc = new Map();
  let activePut = null;

  return {
    // Write the document's system prompt.
    //
    // A hide-time flush (`keepalive`) cannot wait its turn: the page may be
    // unloading, and a request still queued behind an in-flight PUT is never
    // sent at all. Record its per-document sequence number, abort only an
    // in-flight non-keepalive PUT for the SAME document, and skip any queued
    // older writes for that document when their turn arrives.
    putSystemPrompt(docId, value, { keepalive = false } = {}) {
      const mySeq = ++seq;
      if (keepalive) {
        keepaliveSeqByDoc.set(docId, mySeq);
        if (activePut && activePut.docId === docId) {
          activePut.ctrl.abort();
          activePut = null;
        }
      }
      const put = () => {
        if (keepalive) return Promise.resolve(update(docId, { system_prompt: value }, { keepalive: true }));
        if ((keepaliveSeqByDoc.get(docId) ?? 0) > mySeq) return Promise.resolve();
        const ctrl = new AbortController();
        const entry = { docId, ctrl };
        activePut = entry;
        return Promise.resolve(
          update(docId, { system_prompt: value }, { keepalive: false, signal: ctrl.signal }),
        ).finally(() => {
          if (activePut === entry) activePut = null;
        });
      };
      const next = keepalive ? put() : (chain ?? Promise.resolve()).then(put);
      chain = next.catch((err) => {
        if (err?.name === 'AbortError') return;
        onError(`System prompt save failed: ${err.message}`);
      });
      // Handed back so a caller can AWAIT the write. Already `.catch`ed, so it
      // settles rather than rejecting -- a failed save must not stop a send.
      return chain;
    },

    putSystemMedia(docId, blocks) {
      const put = () => update(docId, { system_media: blocks });
      const next = (chain ?? Promise.resolve()).then(put);
      chain = next.catch((err) => {
        onError(`System image save failed: ${err.message}`);
        return null;
      });
      return chain;
    },

    // Stamp which preset(s) this document is RUNNING. Deliberately not chained
    // with the prompt: it is a different column and a slow prompt PUT should
    // not delay it. Accepts either an ordered array (`applied_preset_ids`) or
    // a single legacy preset id (`applied_preset_id`).
    setAppliedPreset(docId, presetIdOrIds) {
      const payload = Array.isArray(presetIdOrIds)
        ? { applied_preset_ids: presetIdOrIds }
        : { applied_preset_id: presetIdOrIds };
      update(docId, payload)
        .catch((err) => onError(`Preset stamp save failed: ${err.message}`));
    },
  };
}
