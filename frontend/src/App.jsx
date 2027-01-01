import { useEffect, useRef, useState } from 'react';
import { compressImageIfNeeded, formatFileSizeMB } from './utils/compressImage.js';

const API_BASE_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '');
const MAX_UPLOAD_BYTES = 5 * 1024 * 1024; // 5 MB
const MAX_COMPRESSED_BYTES = 1024 * 1024; // 1 MB
const ALLOWED_IMAGE_EXTENSIONS = new Set([
  '.jpg',
  '.jpeg',
  '.png',
  '.webp',
  '.gif',
  '.bmp',
  '.tif',
  '.tiff',
  '.heic',
  '.heif',
  '.avif',
  '.jfif',
  '.pjpeg',
  '.pjp',
  '.dib',
  '.ico',
]);

function hasAllowedImageExtension(filename = '') {
  const dotIndex = filename.lastIndexOf('.');
  if (dotIndex === -1) return false;
  return ALLOWED_IMAGE_EXTENSIONS.has(filename.slice(dotIndex).toLowerCase());
}

const SAMPLE_IMAGES = [
  { id: 'monkeypox', label: 'Monkeypox', src: '/samples/mpox.jpg', filename: 'mpox.jpg' },
  { id: 'chickenpox', label: 'Chickenpox', src: '/samples/chickenPox.jpg', filename: 'chickenPox.jpg' },
  { id: 'cowpox', label: 'Cowpox', src: '/samples/Cowpox.jpg', filename: 'Cowpox.jpg' },
  { id: 'hfmd', label: 'HFMD', src: '/samples/HFMD.jpg', filename: 'HFMD.jpg' },
  { id: 'measles', label: 'Measles', src: '/samples/measles.jpg', filename: 'measles.jpg' },
  { id: 'healthy', label: 'Healthy', src: '/samples/healthy-skin.png', filename: 'healthy-skin.png' },
];

function getInitialTheme() {
  const saved = localStorage.getItem('theme');
  if (saved === 'dark' || saved === 'light') {
    return saved;
  }
  return 'light';
}

function getRowModifier(key, value) {
  if (key === 'Disease Prediction' && value === 'Monkeypox') return 'result-row--danger';
  if (key === 'Disease Prediction' && value === 'Healthy') return 'result-row--success';
  if (key === 'Regional Risk Level' && value === 'High') return 'result-row--danger';
  if (key === 'Regional Risk Level' && value === 'Medium') return 'result-row--warning';
  if (key === 'Regional Risk Level' && value === 'Low') return 'result-row--success';
  return '';
}

function getValueModifier(key, value) {
  if (key === 'Disease Prediction' && value === 'Monkeypox') return 'value--danger';
  if (key === 'Disease Prediction' && value === 'Healthy') return 'value--success';
  if (key === 'Regional Risk Level' && value === 'High') return 'value--danger';
  if (key === 'Regional Risk Level' && value === 'Medium') return 'value--warning';
  if (key === 'Regional Risk Level' && value === 'Low') return 'value--success';
  return '';
}

function getStatusEmoji(key, value) {
  if (key === 'Disease Prediction' && value === 'Monkeypox') return '🔴 ';
  if (key === 'Disease Prediction' && value === 'Healthy') return '🟢 ';
  if (key === 'Regional Risk Level' && value === 'High') return '🔴 ';
  if (key === 'Regional Risk Level' && value === 'Medium') return '🟡 ';
  if (key === 'Regional Risk Level' && value === 'Low') return '🟢 ';
  return '';
}

export default function App() {
  const [theme, setTheme] = useState(getInitialTheme);
  const [showDemoModal, setShowDemoModal] = useState(true);
  const [showBanner, setShowBanner] = useState(true);
  const [countries, setCountries] = useState([]);
  const [selectedCountry, setSelectedCountry] = useState('');
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedSampleId, setSelectedSampleId] = useState('');
  const [previewUrl, setPreviewUrl] = useState('');
  const [fileHint, setFileHint] = useState('');
  const [fileHintStatus, setFileHintStatus] = useState('error');
  const [isCompressing, setIsCompressing] = useState(false);
  const [actionCountdown, setActionCountdown] = useState(15);
  const [flashMessage, setFlashMessage] = useState(null);
  const [backendWaking, setBackendWaking] = useState(false);
  const [backendCountdown, setBackendCountdown] = useState(45);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [predictionData, setPredictionData] = useState(null);

  // Camera state
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraHint, setCameraHint] = useState('');
  const [cameraHintStatus, setCameraHintStatus] = useState('error');
  const fileInputRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const cameraStreamRef = useRef(null);

  // Sync theme attribute on <html>
  useEffect(() => {
    if (theme === 'dark') {
      document.documentElement.setAttribute('data-theme', 'dark');
    } else {
      document.documentElement.removeAttribute('data-theme');
    }
    localStorage.setItem('theme', theme);
  }, [theme]);

  // Fetch countries & verify backend is active
  useEffect(() => {
    let cancelled = false;
    fetch(`${API_BASE_URL}/countries`)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load countries');
        return res.json();
      })
      .then((data) => {
        if (!cancelled && Array.isArray(data.countries)) {
          setCountries(data.countries);
          setBackendWaking(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setBackendCountdown(45);
          setBackendWaking(true);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Countdown & auto-refresh when Render backend is waking up
  useEffect(() => {
    if (!backendWaking) return;

    const timer = setInterval(() => {
      setBackendCountdown((prev) => {
        if (prev <= 1) {
          clearInterval(timer);
          window.location.reload();
          return 0;
        }
        return prev - 1;
      });
    }, 1000);

    return () => clearInterval(timer);
  }, [backendWaking]);

  // Visual 15s countdown for Compressing / Predicting states (does not block completion)
  useEffect(() => {
    if (!isCompressing && !isSubmitting) {
      setActionCountdown(15);
      return;
    }

    setActionCountdown(15);
    const timer = setInterval(() => {
      setActionCountdown((prev) => {
        if (prev <= 1) {
          clearInterval(timer);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);

    return () => clearInterval(timer);
  }, [isCompressing, isSubmitting]);

  // Stop camera on unmount
  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  // Scroll to top when switching between form and prediction results
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, [predictionData]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  };

  const validateAndSetFile = async (file, sampleId = '') => {
    if (!file) {
      setSelectedFile(null);
      setSelectedSampleId('');
      setPreviewUrl('');
      setFileHintStatus('error');
      setFileHint('Upload or capture an image first.');
      return false;
    }
    if (!hasAllowedImageExtension(file.name) || (file.type && !file.type.startsWith('image/'))) {
      setSelectedFile(null);
      setSelectedSampleId('');
      setPreviewUrl('');
      setFileHintStatus('error');
      setFileHint('Please select a valid image file.');
      return false;
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(null);
      setSelectedSampleId('');
      setPreviewUrl('');
      setFileHintStatus('error');
      setFileHint('File is too large. Maximum allowed size is 8 MB.');
      return false;
    }

    let finalFile = file;

    if (file.size > MAX_COMPRESSED_BYTES) {
      setIsCompressing(true);
      setSelectedFile(null);
      setPreviewUrl('');
      setFileHintStatus('info');
      setFileHint(`Compressing image (${formatFileSizeMB(file.size)} → under 1 MB)…`);

      try {
        const result = await compressImageIfNeeded(file, MAX_COMPRESSED_BYTES);
        finalFile = result.file;
        setFileHintStatus('success');
        setFileHint(
          `Image compressed from ${formatFileSizeMB(result.originalSize)} to ${formatFileSizeMB(
            result.finalSize
          )}.`
        );
      } catch (err) {
        setSelectedFile(null);
        setSelectedSampleId('');
        setPreviewUrl('');
        setFileHintStatus('error');
        setFileHint(
          err?.message || 'Image compression failed. Please choose a smaller image (under 1 MB).'
        );
        return false;
      } finally {
        setIsCompressing(false);
      }
    } else {
      setFileHint('');
      setFileHintStatus('error');
    }

    setSelectedFile(finalFile);
    setSelectedSampleId(sampleId);
    const reader = new FileReader();
    reader.onload = (e) => {
      setPreviewUrl(e.target?.result || '');
    };
    reader.readAsDataURL(finalFile);
    return true;
  };

  const handleFileChange = async (event) => {
    setCameraHint('');
    setCameraHintStatus('error');
    const file = event.target.files?.[0];
    const ok = await validateAndSetFile(file, '');
    if (!ok && event.target) {
      event.target.value = '';
    }
  };

  const handleSelectSample = async (sampleId) => {
    setCameraHint('');
    setCameraHintStatus('error');
    if (!sampleId) {
      setSelectedSampleId('');
      setSelectedFile(null);
      setPreviewUrl('');
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
      return;
    }

    const sample = SAMPLE_IMAGES.find((item) => item.id === sampleId);
    if (!sample) return;

    try {
      const res = await fetch(sample.src);
      if (!res.ok) throw new Error('Failed to load sample image');
      const blob = await res.blob();
      const file = new File([blob], sample.filename, {
        type: blob.type || 'image/jpeg',
      });
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
      validateAndSetFile(file, sample.id);
    } catch {
      setFileHint('Could not load the selected sample image.');
    }
  };

  const startCamera = async () => {
    setCameraHint('');
    setCameraHintStatus('error');
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraHint('Camera is not supported in this browser. Use Upload instead.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' } },
        audio: false,
      });
      cameraStreamRef.current = stream;
      setCameraActive(true);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
    } catch {
      setCameraHint(
        'Could not access the camera. Allow permission and retry (camera works on HTTPS/localhost).'
      );
    }
  };

  const stopCamera = () => {
    if (cameraStreamRef.current) {
      for (const track of cameraStreamRef.current.getTracks()) {
        track.stop();
      }
      cameraStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  };

  const takePhoto = async () => {
    setCameraHint('');
    setCameraHintStatus('error');
    const video = videoRef.current;
    const canvas = canvasRef.current;

    if (!cameraStreamRef.current || !video || !video.videoWidth || !video.videoHeight) {
      setCameraHintStatus('error');
      setCameraHint('Camera is not running. Click Open camera first.');
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92));
    if (!blob) {
      setCameraHintStatus('error');
      setCameraHint('Could not capture photo. Try again.');
      return;
    }

    const capturedFile = new File([blob], 'capture.jpg', { type: 'image/jpeg' });
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    const ok = await validateAndSetFile(capturedFile, '');
    if (ok) {
      setCameraHintStatus('success');
      setCameraHint('Photo captured');
    }
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setFlashMessage(null);

    if (!selectedFile) {
      setFileHint('Upload or capture an image first.');
      return;
    }

    stopCamera();
    setIsSubmitting(true);

    try {
      const formData = new FormData();
      formData.append('image', selectedFile);
      formData.append('country', selectedCountry);

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        setFlashMessage({
          category: 'danger',
          text:
            errData.detail ||
            'Could not read the uploaded file as an image. Please try a valid image.',
        });
        return;
      }

      const data = await response.json();
      setPredictionData(data);
    } catch {
      setBackendCountdown(45);
      setBackendWaking(true);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleReset = () => {
    setPredictionData(null);
    setSelectedFile(null);
    setSelectedSampleId('');
    setPreviewUrl('');
    setFileHint('');
    setFileHintStatus('error');
    setCameraHint('');
    setCameraHintStatus('error');
    setIsCompressing(false);
    setFlashMessage(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="page-wrapper">
      {/* ── Demo Welcome Pop-up ── */}
      {showDemoModal && !predictionData && (
        <div
          className="demo-modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="demoModalTitle"
        >
          <div className="demo-modal">
            <button
              type="button"
              className="demo-modal-close"
              aria-label="Close demo notice"
              onClick={() => setShowDemoModal(false)}
            >
              <i className="ri-close-line" aria-hidden="true" />
            </button>
            <h2 id="demoModalTitle" className="demo-modal-title">
              Welcome — Project Demo Notice
            </h2>
            <p className="demo-modal-subtitle">
              This is an academic portfolio demo for Mpox skin lesion classification and regional
              outbreak risk estimation.
            </p>
            <ul className="demo-modal-list">
              <li>
                <strong>Disease Classification:</strong> Uses an EfficientNet ONNX model to
                classify 6 skin classes (Monkeypox, Chickenpox, Cowpox, HFMD, Measles, Healthy).
              </li>
              <li>
                <strong>Outbreak Risk Estimation:</strong> Uses an LSTM ONNX model to estimate
                regional risk when Monkeypox is detected.
              </li>
              <li>
                <strong>Render Hosting Note:</strong> When deployed on Render&apos;s free tier, the
                first request may have a slight cold-start delay — please wait a moment.
              </li>
            </ul>
            <div className="demo-modal-actions">
              <button
                type="button"
                className="btn-predict"
                onClick={() => setShowDemoModal(false)}
              >
                Got it
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ── Header ── */}
      <header className="site-header">
        <div className="header-inner">
          <div className="header-content">
            <span className="logo-icon">🦠</span>
            <div>
              <h1 className="site-title">Integrated Mpox System</h1>
              <p className="site-subtitle">Disease Detection &amp; Outbreak Risk Prediction</p>
            </div>
          </div>
          <div className="header-actions">
            <button
              type="button"
              className="theme-toggle-btn"
              id="themeToggle"
              title="Toggle theme"
              aria-label="Toggle between light and dark theme"
              onClick={toggleTheme}
            >
              <i
                id="themeIcon"
                className={theme === 'dark' ? 'ri-sun-line' : 'ri-moon-line'}
                aria-hidden="true"
              />
            </button>
          </div>
        </div>
      </header>

      {/* ── Closable Demo Banner ── */}
      {showBanner && (
        <div className="demo-banner-wrap">
          <div className="demo-banner" role="alert">
            <div className="demo-banner-text">
              <i className="ri-information-line demo-banner-icon" aria-hidden="true" />
              <span>
                <strong>Demo Notice:</strong> The model may make incorrect decisions sometimes —
                please consider this a demonstration only, not medical advice.
              </span>
            </div>
            <button
              type="button"
              className="demo-banner-close"
              aria-label="Dismiss notice"
              onClick={() => setShowBanner(false)}
            >
              <i className="ri-close-line" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {/* ── Backend waking / Flash messages ── */}
      {backendWaking && (
        <div className="flash-container">
          <div className="flash flash--warning" role="status">
            Please wait while the Render backend is initializing. The page will auto-refresh in{' '}
            <strong>{backendCountdown}s</strong>, or you can refresh manually.
          </div>
        </div>
      )}

      {flashMessage && (
        <div className="flash-container">
          <div className={`flash flash--${flashMessage.category}`}>{flashMessage.text}</div>
        </div>
      )}

      {/* ── Main content ── */}
      <main className="main-content">
        {!predictionData ? (
          <div className="card">
            <p className="card-intro">
              Upload a skin-lesion image and select a country. The system will classify the disease
              and — if Monkeypox is detected — estimate the regional outbreak risk.
            </p>

            <form onSubmit={handleSubmit} className="predict-form" id="predictForm">
              {/* Image inputs (stacked in one box for mobile) */}
              <div className="image-source-stack">
                {/* Image upload */}
                <div className="form-group">
                  <label className="form-label" htmlFor="image">
                    <i className="ri-image-line label-icon" aria-hidden="true" /> Skin Lesion Image
                  </label>
                  <div className="file-drop-zone" id="dropZone">
                    <input
                      ref={fileInputRef}
                      type="file"
                      id="image"
                      name="image"
                      accept="image/*"
                      className="file-input"
                      onChange={handleFileChange}
                    />
                    <div className={`drop-prompt${previewUrl ? ' hidden' : ''}`} id="dropPrompt">
                      <i className="ri-folder-upload-line drop-icon" aria-hidden="true" />
                      <span>Click to browse or drag &amp; drop</span>
                      <span className="drop-hint">Any image file accepted</span>
                    </div>
                    <img
                      id="imagePreview"
                      src={previewUrl || undefined}
                      className={`image-preview${previewUrl ? '' : ' hidden'}`}
                      alt="Preview"
                    />
                  </div>
                  {fileHint && (
                    <p
                      id="fileHint"
                      className={`file-hint${fileHintStatus === 'info'
                        ? ' file-hint--info'
                        : fileHintStatus === 'success'
                          ? ' file-hint--success'
                          : ''
                        }`}
                    >
                      {fileHint}
                    </p>
                  )}
                </div>

                {/* Sample class images (before camera box) */}
                <div className="form-group">
                  <div className="sample-header-row">
                    <label className="form-label" htmlFor="sampleSelect">
                      <i className="ri-gallery-line label-icon" aria-hidden="true" /> Sample Class
                      Images (optional)
                    </label>
                    <select
                      id="sampleSelect"
                      className="form-input sample-select"
                      value={selectedSampleId}
                      onChange={(e) => handleSelectSample(e.target.value)}
                    >
                      <option value="">Select a sample image…</option>
                      {SAMPLE_IMAGES.map((sample) => (
                        <option key={sample.id} value={sample.id}>
                          {sample.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="sample-grid">
                    {SAMPLE_IMAGES.map((sample) => (
                      <button
                        key={sample.id}
                        type="button"
                        className={`sample-card${selectedSampleId === sample.id ? ' sample-card--active' : ''
                          }`}
                        onClick={() => handleSelectSample(sample.id)}
                      >
                        <img
                          src={sample.src}
                          alt={sample.label}
                          className="sample-thumb"
                          loading="lazy"
                        />
                        <span className="sample-name">{sample.label}</span>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Camera capture */}
                <div className="form-group">
                  <label className="form-label">
                    <i className="ri-camera-line label-icon" aria-hidden="true" /> Capture From
                    Camera (optional)
                  </label>
                  <div className="camera-box">
                    <div className="camera-actions">
                      <button
                        type="button"
                        className="btn-secondary"
                        id="startCameraBtn"
                        disabled={cameraActive}
                        onClick={startCamera}
                      >
                        <i className="ri-camera-lens-line" aria-hidden="true" />
                        <span>Open camera</span>
                      </button>
                      <button
                        type="button"
                        className="btn-secondary"
                        id="takePhotoBtn"
                        disabled={!cameraActive}
                        onClick={takePhoto}
                      >
                        <i className="ri-camera-3-line" aria-hidden="true" />
                        <span>Take photo</span>
                      </button>
                      <button
                        type="button"
                        className="btn-secondary"
                        id="stopCameraBtn"
                        disabled={!cameraActive}
                        onClick={stopCamera}
                      >
                        <i className="ri-stop-line" aria-hidden="true" />
                        <span>Stop</span>
                      </button>
                    </div>

                    <video
                      ref={videoRef}
                      id="cameraVideo"
                      className={`camera-video${cameraActive ? '' : ' hidden'}`}
                      autoPlay
                      playsInline
                    />
                    <canvas ref={canvasRef} id="cameraCanvas" className="hidden" />
                    {cameraHint && (
                      <p
                        id="cameraHint"
                        className={`file-hint${cameraHintStatus === 'success' ? ' file-hint--success' : ''
                          }`}
                      >
                        {cameraHint}
                      </p>
                    )}
                  </div>
                </div>
              </div>

              {/* Country selector */}
              <div className="form-group">
                <label className="form-label" htmlFor="country">
                  <i className="ri-earth-line label-icon" aria-hidden="true" /> Country / Region
                </label>
                <input
                  type="text"
                  id="country"
                  name="country"
                  className="form-input"
                  list="countries-list"
                  placeholder="Type or Select the Country"
                  value={selectedCountry}
                  onChange={(e) => setSelectedCountry(e.target.value)}
                  autoComplete="off"
                  required
                />
                <datalist id="countries-list">
                  {countries.map((c) => (
                    <option key={c} value={c} />
                  ))}
                </datalist>
              </div>

              <button
                type="submit"
                className="btn-predict"
                disabled={!selectedFile || isCompressing || isSubmitting}
              >
                <span>
                  {isCompressing
                    ? `Compressing...${actionCountdown > 0 ? ` ${actionCountdown}s` : ''}`
                    : isSubmitting
                    ? `Predicting...${actionCountdown > 0 ? ` ${actionCountdown}s` : ''}`
                    : 'Predict'}
                </span>
              </button>
            </form>
          </div>
        ) : predictionData.result?.error ? (
          /* ── Error / Invalid image ── */
          <div className="card result-card">
            <div className="result-badge result-badge--warning">
              ⚠️ {predictionData.result.error}
            </div>
            <p className="result-disclaimer">
              <strong>Disclaimer:</strong> Model results may be inaccurate and are provided for
              demonstration purposes only — not as medical advice.
            </p>
            <button type="button" onClick={handleReset} className="btn-back">
              ← Predict Again
            </button>
          </div>
        ) : (
          /* ── Split layout: image + results ── */
          <div className="result-grid">
            {/* Uploaded image */}
            <div className="card result-image-card">
              <h2 className="card-section-title">Uploaded Image</h2>
              <img
                src={`data:image/jpeg;base64,${predictionData.img_b64}`}
                alt="Uploaded lesion image"
                className="result-image"
              />
            </div>

            {/* Prediction results */}
            <div className="card result-details-card">
              <h2 className="card-section-title">Prediction Results</h2>

              <div className="result-meta">
                <span className="meta-chip">🌍 {predictionData.country}</span>
              </div>

              <div className="result-table">
                {Object.entries(predictionData.result || {}).map(([key, value]) => (
                  <div
                    key={key}
                    className={`result-row ${getRowModifier(key, value)}`.trim()}
                  >
                    <span className="result-key">{key}</span>
                    <span className={`result-value ${getValueModifier(key, value)}`.trim()}>
                      {getStatusEmoji(key, value)}
                      {value}
                      {key === 'Regional Risk Level' && (
                        <span className="result-date-note">As of Feb 2025</span>
                      )}
                    </span>
                  </div>
                ))}
              </div>

              <p className="result-disclaimer">
                <strong>Disclaimer:</strong> These results may be inaccurate and are intended for
                demonstration purposes only. Please consult a qualified healthcare professional for
                medical diagnosis.
              </p>

              <button type="button" onClick={handleReset} className="btn-predict">
                ← Predict Again
              </button>
            </div>
          </div>
        )}
      </main>

      <footer className="site-footer">
        <p>MPOX Classification &amp; Predictive Modeling &copy; 2027</p>
      </footer>
    </div>
  );
}
