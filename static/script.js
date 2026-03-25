document.addEventListener('DOMContentLoaded', () => {
    const textInput = document.getElementById('text-input');
    const analyzeBtn = document.getElementById('analyze-btn');
    const resultsContainer = document.getElementById('results-grid');
    const btnText = document.getElementById('btn-text');
    const spinner = document.getElementById('spinner');

    // Analysis results containers
    const lexiconLabel = document.getElementById('lexicon-label');
    const lexiconScore = document.getElementById('lexicon-score');
    const lexiconBar = document.getElementById('lexicon-bar');
    
    const mlLabel = document.getElementById('ml-label');
    const mlScore = document.getElementById('ml-score');
    const mlBar = document.getElementById('ml-bar');

    const updateUI = (data) => {
        // Show results
        resultsContainer.classList.add('visible');

        // Update Lexicon Result
        const lexLabelStr = data.lexicon.label;
        const lexCompScore = data.lexicon.scores.compound;
        
        lexiconLabel.textContent = lexLabelStr;
        lexiconLabel.className = `sentiment-label ${lexLabelStr.toLowerCase()}`;
        lexiconScore.textContent = `Compound: ${lexCompScore.toFixed(3)}`;
        
        // Map compound [-1, 1] to [0, 100]%
        const lexBarWidth = ((lexCompScore + 1) / 2) * 100;
        lexiconBar.style.width = `${lexBarWidth}%`;
        lexiconBar.style.background = lexCompScore >= 0 ? 'var(--positive-color)' : 'var(--negative-color)';

        // Update ML Result
        const mlLabelStr = data.ml.label === 'pos' ? 'Positive' : 'Negative';
        const mlProb = data.ml.probabilities[data.ml.label] * 100;
        
        mlLabel.textContent = mlLabelStr;
        mlLabel.className = `sentiment-label ${mlLabelStr.toLowerCase()}`;
        mlScore.textContent = `Confidence: ${mlProb.toFixed(1)}%`;
        
        // Map confidence to width
        mlBar.style.width = `${mlProb}%`;
        mlBar.style.background = mlLabelStr === 'Positive' ? 'var(--positive-color)' : 'var(--negative-color)';
    };

    analyzeBtn.addEventListener('click', async () => {
        const text = textInput.value.trim();
        if (!text) return;

        // Visual state: loading
        analyzeBtn.disabled = true;
        btnText.style.display = 'none';
        spinner.style.display = 'block';

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text }),
            });

            if (!response.ok) throw new Error('Prediction failed');
            
            const data = await response.json();
            updateUI(data);

        } catch (error) {
            console.error('Error:', error);
            alert('Something went wrong. Please try again later.');
        } finally {
            // Restore visual state
            analyzeBtn.disabled = false;
            btnText.style.display = 'block';
            spinner.style.display = 'none';
        }
    });

    // Handle pressing Enter (with Ctrl) to analyze
    textInput.addEventListener('keydown', (e) => {
        if (e.ctrlKey && e.key === 'Enter') {
            analyzeBtn.click();
        }
    });
});
