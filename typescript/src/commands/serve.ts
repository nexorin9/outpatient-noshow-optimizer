/**
 * serve command - starts Express web dashboard
 */
import express, { Request, Response } from 'express';
import cors from 'cors';
import path from 'path';
import fs from 'fs';

export async function serveCommand(args: {
  port?: number;
  staticDir?: string;
}): Promise<void> {
  const app = express();
  app.use(cors());
  app.use(express.json());

  const staticDir = args.staticDir || path.join(__dirname, '../../../public');
  const dataDir = path.join(__dirname, '../../../data/demo');

  // GET /api/predictions - returns prediction results
  app.get('/api/predictions', (_req: Request, res: Response) => {
    const predictionsPath = path.join(dataDir, 'sample_predictions.json');
    if (fs.existsSync(predictionsPath)) {
      res.json(JSON.parse(fs.readFileSync(predictionsPath, 'utf-8')));
    } else {
      res.json({ predictions: [] });
    }
  });

  // GET /api/optimizations - returns optimization results
  app.get('/api/optimizations', (_req: Request, res: Response) => {
    const optPath = path.join(dataDir, '../optimal_slots.json');
    if (fs.existsSync(optPath)) {
      res.json(JSON.parse(fs.readFileSync(optPath, 'utf-8')));
    } else {
      res.json({ optimizations: [] });
    }
  });

  // GET /api/departments - returns department list
  app.get('/api/departments', (_req: Request, res: Response) => {
    const masterPath = path.join(dataDir, 'sample_master.csv');
    if (fs.existsSync(masterPath)) {
      // Parse CSV and extract unique departments
      const content = fs.readFileSync(masterPath, 'utf-8');
      const lines = content.split('\n').slice(1);
      const departments = [...new Set(lines
        .filter(l => l.trim())
        .map(l => l.split(',')[1])
      )];
      res.json({ departments });
    } else {
      res.json({ departments: [] });
    }
  });

  // GET /api/report-summary - returns report summary
  app.get('/api/report-summary', (_req: Request, res: Response) => {
    const summaryPath = path.join(dataDir, 'report_summary.json');
    if (fs.existsSync(summaryPath)) {
      res.json(JSON.parse(fs.readFileSync(summaryPath, 'utf-8')));
    } else {
      res.json({ total_appointments: 0, noshow_rate: 0 });
    }
  });

  // Serve static files
  if (fs.existsSync(staticDir)) {
    app.use(express.static(staticDir));
    app.get('/', (_req: Request, res: Response) => {
      res.sendFile(path.join(staticDir, 'index.html'));
    });
  }

  const port = args.port || 3000;
  app.listen(port, () => {
    console.log(`Dashboard server running on http://localhost:${port}`);
  });
}
