document.addEventListener('DOMContentLoaded', () => {
    const uploadInput = document.getElementById('pdf-upload');
    const uploadBtn = document.getElementById('upload-btn');
    const uploadStatus = document.getElementById('upload-status');
    const papersList = document.getElementById('papers-list');
    const chatHistory = document.getElementById('chat-history');
    const chatInput = document.getElementById('chat-input');
    const sendBtn = document.getElementById('send-btn');
    const loadingIndicator = document.getElementById('loading-indicator');

    let hasIndexedPapers = false;

    // Load initial papers
    fetchPapers();

    async function fetchPapers() {
        try {
            const res = await fetch('/api/papers');
            const data = await res.json();
            
            papersList.innerHTML = '';
            hasIndexedPapers = Object.keys(data.papers).length > 0;
            
            if (!hasIndexedPapers) {
                papersList.innerHTML = '<li><span style="opacity: 0.5">No papers indexed yet.</span></li>';
                return;
            }

            for (const [id, meta] of Object.entries(data.papers)) {
                const li = document.createElement('li');
                li.innerHTML = `<strong>${meta.title}</strong><br/><span style="font-size:0.8em; opacity: 0.7">${meta.num_pages} pages</span>`;
                papersList.appendChild(li);
            }
        } catch (e) {
            console.error("Failed to fetch papers:", e);
        }
    }

    // Upload logic
    uploadBtn.addEventListener('click', async () => {
        const files = uploadInput.files;
        if (files.length === 0) {
            uploadStatus.textContent = "Please select at least one PDF first.";
            return;
        }

        const formData = new FormData();
        for (let i = 0; i < files.length; i++) {
            formData.append("files", files[i]);
        }

        uploadStatus.innerHTML = "<span style='color: var(--text-primary)'>Uploading and indexing...</span>";
        uploadBtn.disabled = true;

        try {
            const res = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });

            const data = await res.json();
            let successCount = 0;
            data.uploaded.forEach(item => {
                if(item.status === 'success') successCount++;
            });

            uploadStatus.innerHTML = `<span style="color: var(--success)">✅ Successfully indexed ${successCount} PDF(s).</span>`;
            uploadInput.value = '';
            fetchPapers();
        } catch (e) {
            uploadStatus.innerHTML = `<span style="color: var(--danger)">❌ Upload failed.</span>`;
            console.error(e);
        } finally {
            uploadBtn.disabled = false;
        }
    });

    // Chat logic
    async function handleAsk() {
        const query = chatInput.value.trim();
        if (!query) return;

        if (!hasIndexedPapers) {
            alert("Please upload and index a PDF first.");
            return;
        }

        // Add user message
        const userMsg = document.createElement('div');
        userMsg.className = 'chat-message message-user';
        userMsg.textContent = query;
        chatHistory.appendChild(userMsg);
        
        chatInput.value = '';
        chatHistory.scrollTop = chatHistory.scrollHeight;

        // Show loading
        loadingIndicator.classList.remove('hidden');
        sendBtn.disabled = true;

        try {
            const res = await fetch('/api/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: query })
            });
            const data = await res.json();

            // Clear empty state if it's there
            const emptyState = chatHistory.querySelector('.empty-state');
            if (emptyState) emptyState.remove();

            renderAnswer(data);
        } catch (e) {
            console.error(e);
            const errMsg = document.createElement('div');
            errMsg.className = 'chat-message message-ai';
            errMsg.innerHTML = `<span style="color: var(--danger)">Server error: ${e.message}</span>`;
            chatHistory.appendChild(errMsg);
        } finally {
            loadingIndicator.classList.add('hidden');
            sendBtn.disabled = false;
            chatHistory.scrollTop = chatHistory.scrollHeight;
        }
    }

    function renderAnswer(data) {
        const wrap = document.createElement('div');
        wrap.className = 'chat-message message-ai';

        // Badge
        let badgeText = data.used_query_expansion ? '🟡 Query expansion was used' : '🟢 Evidence sufficient';
        badgeText += data.sufficiency_reasoning ? ' — ' + data.sufficiency_reasoning : '';
        const badgeHtml = `<div class="badge">${badgeText}</div>`;

        // Answer
        const answerHtml = `<div class="answer">${escapeHtml(data.answer).replace(/\n/g, '<br/>')}</div>`;

        // Contradictions
        let contradictionsHtml = '';
        if (data.contradictions && data.contradictions.length > 0) {
            contradictionsHtml = `<div class="contradictions">
                <h4>⚠️ ${data.contradictions.length} contradiction(s) detected between papers</h4>`;
            data.contradictions.forEach(c => {
                contradictionsHtml += `<p><strong>${escapeHtml(c.paper_a)}</strong> vs <strong>${escapeHtml(c.paper_b)}</strong>: ${escapeHtml(c.explanation)}</p>`;
            });
            contradictionsHtml += `</div>`;
        }

        // Citations
        let citationsListHtml = data.citations.map((c, i) => `<li>[${i+1}] ${escapeHtml(c)}</li>`).join('');
        const citationsHtml = `
            <details class="details">
                <summary>📎 Sources (${data.citations.length})</summary>
                <div class="details-content"><ul>${citationsListHtml}</ul></div>
            </details>
        `;

        // Evidence
        let evidenceBlocks = '';
        if (data.evidence) {
            data.evidence.forEach((ev, i) => {
                evidenceBlocks += `<div class="chunk">
                    <strong>[${i+1}] ${escapeHtml(ev.citation_label)}</strong> — Score: <code>${ev.score.toFixed(3)}</code><br/>
                    ${escapeHtml(ev.text.substring(0, 400))}...
                </div><hr/>`;
            });
        }
        const evidenceHtml = `
            <details class="details">
                <summary>🔍 Evidence used</summary>
                <div class="details-content">${evidenceBlocks}</div>
            </details>
        `;

        wrap.innerHTML = badgeHtml + answerHtml + contradictionsHtml + citationsHtml + evidenceHtml;
        chatHistory.appendChild(wrap);
    }

    sendBtn.addEventListener('click', handleAsk);
    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') handleAsk();
    });

    function escapeHtml(unsafe) {
        if(!unsafe) return '';
        return unsafe.toString()
             .replace(/&/g, "&amp;")
             .replace(/</g, "&lt;")
             .replace(/>/g, "&gt;")
             .replace(/"/g, "&quot;")
             .replace(/'/g, "&#039;");
    }
});
