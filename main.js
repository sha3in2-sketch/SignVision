const { app, BrowserWindow } = require('electron');
const path = require('path');
const { spawn } = require('child_process');
const fs = require('fs');
const net = require('net');

let mainWindow;
let pythonProcess;

// Function to check if port is available
function isPortAvailable(port) {
  return new Promise((resolve) => {
    const server = net.createServer()
      .once('error', () => resolve(false))
      .once('listening', () => {
        server.close();
        resolve(true);
      })
      .listen(port);
  });
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1200,
    height: 800,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true
    }
  });

  startFlaskServer();
}

function startFlaskServer() {
  const flaskAppPath = path.join(__dirname, 'app.py');
  
  if (!fs.existsSync(flaskAppPath)) {
    console.error('Flask app not found at:', flaskAppPath);
    return;
  }

  console.log('Starting Flask server...');

  pythonProcess = spawn('python', [flaskAppPath], {
    env: {
      ...process.env,
      PYTHONIOENCODING: 'utf-8',
      PYTHONUTF8: '1',
      FLASK_ENV: 'development'
    }
  });

  pythonProcess.stdout.on('data', (data) => {
    const output = data.toString().trim();
    console.log('Flask:', output);
    
    if (output.includes('Running on')) {
      console.log('Flask server started successfully!');
      // Load the URL now that Flask is ready
      setTimeout(() => {
        mainWindow.loadURL('http://localhost:5000');
      }, 1000);
    }
  });

  pythonProcess.stderr.on('data', (data) => {
    const error = data.toString().trim();
    console.error('Flask Error:', error);
  });

  pythonProcess.on('close', (code) => {
    console.log(`Flask process exited with code ${code}`);
  });

  // Alternative: Wait a bit then try to load
  setTimeout(() => {
    mainWindow.loadURL('http://localhost:5000');
  }, 5000);
}

app.whenReady().then(createWindow);

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    if (pythonProcess) {
      pythonProcess.kill();
    }
    app.quit();
  }
});

app.on('activate', () => {
  if (BrowserWindow.getAllWindows().length === 0) {
    createWindow();
  }
});

app.on('before-quit', () => {
  if (pythonProcess) {
    pythonProcess.kill();
  }
});