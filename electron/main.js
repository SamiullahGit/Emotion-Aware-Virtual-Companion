'use strict';

const { app, BrowserWindow, ipcMain, session } = require('electron');
const { spawn } = require('child_process');
const path = require('path');
const http = require('http');
const fs = require('fs');

// ---------------------------------------------------------------------------
// Globals
// ---------------------------------------------------------------------------

let mainWindow = null;
let pythonProcess = null;

// Root of the project (one level up from electron/)
const PROJECT_ROOT = path.join(__dirname, '..');

// ---------------------------------------------------------------------------
// Backend launcher
// ---------------------------------------------------------------------------

function startPythonBackend() {
  // Use train_venv (Python 3.11 + TensorFlow) for real emotion detection
  const pythonExe = path.join(PROJECT_ROOT, 'train_venv', 'Scripts', 'python.exe');
  const backendDir = path.join(PROJECT_ROOT, 'backend');

  // Read .env file if present and merge into env
  const env = Object.assign({}, process.env);

  const envFile = path.join(PROJECT_ROOT, '.env');
  if (fs.existsSync(envFile)) {
    const lines = fs.readFileSync(envFile, 'utf8').split('\n');
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const idx = trimmed.indexOf('=');
      if (idx > 0) {
        const key = trimmed.slice(0, idx).trim();
        const val = trimmed.slice(idx + 1).trim();
        env[key] = val;
      }
    }
  }

  console.log('[Main] Starting Python backend…');
  console.log(`[Main] Python: ${pythonExe}`);
  console.log(`[Main] CWD:    ${backendDir}`);

  pythonProcess = spawn(pythonExe, [
    '-m', 'uvicorn', 'main:app',
    '--host', '127.0.0.1',
    '--port', '8000',
  ], {
    cwd: backendDir,
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  pythonProcess.stdout.on('data', (d) => process.stdout.write(`[Backend] ${d}`));
  pythonProcess.stderr.on('data', (d) => process.stderr.write(`[Backend] ${d}`));

  pythonProcess.on('exit', (code, signal) => {
    console.log(`[Main] Python process exited: code=${code} signal=${signal}`);
    pythonProcess = null;
  });

  pythonProcess.on('error', (err) => {
    console.error(`[Main] Failed to start Python: ${err.message}`);
  });
}

// ---------------------------------------------------------------------------
// Wait for backend
// ---------------------------------------------------------------------------

function waitForBackend(maxMs = 15000) {
  return new Promise((resolve) => {
    const start = Date.now();
    const interval = setInterval(() => {
      const req = http.get('http://127.0.0.1:8000/health', (res) => {
        if (res.statusCode === 200) {
          clearInterval(interval);
          console.log('[Main] Backend is ready.');
          resolve(true);
        }
      });
      req.on('error', () => {
        // Not ready yet — check timeout
        if (Date.now() - start >= maxMs) {
          clearInterval(interval);
          console.warn('[Main] Backend did not start in time — loading anyway.');
          resolve(false);
        }
      });
      req.setTimeout(300, () => req.destroy());
    }, 400);
  });
}

// ---------------------------------------------------------------------------
// Create window
// ---------------------------------------------------------------------------

async function createWindow() {
  const loadingPath = path.join(PROJECT_ROOT, 'frontend', 'loading.html');

  mainWindow = new BrowserWindow({
    width: 1400,
    height: 860,
    minWidth: 1100,
    minHeight: 700,
    frame: false,
    backgroundColor: '#06060E',
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      webSecurity: false,          // allow loading localhost from file://
    },
  });

  // Show splash screen first
  mainWindow.loadFile(loadingPath);
  mainWindow.once('ready-to-show', () => mainWindow.show());

  // Handle window state change events
  mainWindow.on('maximize', () => {
    mainWindow.webContents.send('window-state-changed', { maximized: true });
  });
  mainWindow.on('unmaximize', () => {
    mainWindow.webContents.send('window-state-changed', { maximized: false });
  });

  // Wait for backend, then navigate to the app
  const ready = await waitForBackend(15000);
  if (ready) {
    mainWindow.loadURL('http://127.0.0.1:8000');
  } else {
    // Load index.html directly from disk as fallback
    const indexPath = path.join(PROJECT_ROOT, 'frontend', 'index.html');
    if (fs.existsSync(indexPath)) {
      mainWindow.loadFile(indexPath);
    } else {
      mainWindow.loadURL('http://127.0.0.1:8000');
    }
  }

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

// ---------------------------------------------------------------------------
// IPC handlers — window controls
// ---------------------------------------------------------------------------

ipcMain.on('window-minimize', () => {
  mainWindow?.minimize();
});

ipcMain.on('window-maximize', () => {
  if (mainWindow?.isMaximized()) {
    mainWindow.unmaximize();
  } else {
    mainWindow?.maximize();
  }
});

ipcMain.on('window-close', () => {
  mainWindow?.close();
});

ipcMain.handle('window-is-maximized', () => {
  return mainWindow?.isMaximized() ?? false;
});

// ---------------------------------------------------------------------------
// App lifecycle
// ---------------------------------------------------------------------------

app.whenReady().then(async () => {
  // Clear cached files so code changes always take effect
  await session.defaultSession.clearCache();
  await session.defaultSession.clearStorageData({ storages: ['cachestorage'] });

  // Grant camera and microphone permissions automatically
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback) => {
    const allowed = ['media', 'camera', 'microphone', 'audioCapture', 'videoCapture'];
    callback(allowed.includes(permission));
  });

  session.defaultSession.setPermissionCheckHandler((webContents, permission) => {
    const allowed = ['media', 'camera', 'microphone', 'audioCapture', 'videoCapture'];
    return allowed.includes(permission);
  });

  startPythonBackend();

  // Give the backend a brief head-start before showing the window
  setTimeout(createWindow, 1500);

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  // Kill the Python process before quitting
  if (pythonProcess) {
    console.log('[Main] Killing Python backend…');
    try {
      process.platform === 'win32'
        ? spawn('taskkill', ['/pid', String(pythonProcess.pid), '/f', '/t'])
        : pythonProcess.kill('SIGTERM');
    } catch (e) {
      console.warn('[Main] Could not kill backend:', e.message);
    }
    pythonProcess = null;
  }

  if (process.platform !== 'darwin') app.quit();
});
