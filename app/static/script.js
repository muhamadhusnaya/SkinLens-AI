const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const imagePreview = document.getElementById('image-preview');
const dropContent = document.getElementById('drop-content');
const analyzeBtn = document.getElementById('analyze-btn');
const modelSelect = document.getElementById('model-select');

const resultSection = document.getElementById('result-section');
const loadingOverlay = document.getElementById('loadingOverlay');
const resOriginal = document.getElementById('res-original');
const resGt = document.getElementById('res-gt');
const resMask = document.getElementById('res-mask');
const resGradcam = document.getElementById('res-gradcam');
const gtContainer = document.getElementById('gt-container');
const gradcamContainer = document.getElementById('gradcam-container');

let currentFile = null;

// Dataset Samples Handling
const sampleImages = document.querySelectorAll('.dataset-thumb');
sampleImages.forEach(thumb => {
    thumb.addEventListener('click', function() {
        // Clear selection
        sampleImages.forEach(t => t.classList.remove('border-primary', 'bg-blue-100'));
        this.classList.add('border-primary', 'bg-blue-100');
        
        const idx = this.getAttribute('data-idx');
        const imgSrc = this.querySelector('img').src;
        
        // Show in preview
        imagePreview.src = imgSrc;
        imagePreview.classList.remove('hidden');
        dropContent.classList.add('hidden');
        
        // Disable analyze button as we don't need to analyze a pre-computed sample
        analyzeBtn.disabled = true;
        currentFile = null;
        
        // Show results immediately
        resOriginal.src = `samples/sample${idx}_ori.jpg`;
        resGt.src = `samples/sample${idx}_mask.png`;
        resMask.src = `samples/sample${idx}_mask.png`;
        resGradcam.src = `samples/sample${idx}_gradcam.png`;
        
        gtContainer.style.display = 'block';
        gradcamContainer.style.display = 'block';
        
        resultSection.classList.remove('hidden');
        resultSection.scrollIntoView({ behavior: 'smooth' });
    });
});

dropZone.addEventListener('click', () => {
    fileInput.click();
});

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('bg-blue-100');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('bg-blue-100');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('bg-blue-100');
    if (e.dataTransfer.files.length) {
        handleFiles(e.dataTransfer.files);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFiles(e.target.files);
    }
});

function handleFiles(files) {
    if (files.length > 0) {
        const file = files[0];
        if (file.type.startsWith('image/')) {
            currentFile = file;
            sampleImages.forEach(t => t.classList.remove('border-primary', 'bg-blue-100'));
            
            const reader = new FileReader();
            reader.readAsDataURL(file);
            reader.onload = function() {
                imagePreview.src = reader.result;
                imagePreview.classList.remove('hidden');
                dropContent.classList.add('hidden');
                analyzeBtn.disabled = false;
                
                resOriginal.src = reader.result;
                resultSection.classList.add('hidden');
            }
        } else {
            alert('Silakan unggah file gambar (JPG/PNG)');
        }
    }
}

analyzeBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    analyzeBtn.disabled = true;
    loadingOverlay.style.display = 'flex';
    resultSection.classList.add('hidden');
    
    // Hide GT and GradCAM for new uploads
    gtContainer.style.display = 'none';
    gradcamContainer.style.display = 'none';
    
    const formData = new FormData();
    formData.append('file', currentFile);
    formData.append('model_type', modelSelect.value);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            resMask.src = 'data:image/png;base64,' + data.mask_base64;
            if (data.gradcam_base64) {
                resGradcam.src = 'data:image/png;base64,' + data.gradcam_base64;
                gradcamContainer.style.display = 'block';
            }
            resultSection.classList.remove('hidden');
        } else {
            alert('Terjadi kesalahan: ' + data.detail);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Gagal terhubung ke server.');
    } finally {
        analyzeBtn.disabled = false;
        loadingOverlay.style.display = 'none';
        
        if (!resultSection.classList.contains('hidden')) {
            resultSection.scrollIntoView({ behavior: 'smooth' });
        }
    }
});
