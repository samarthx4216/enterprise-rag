CREATE TABLE IF NOT EXISTS nodes (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) UNIQUE NOT NULL,
    status VARCHAR(20) DEFAULT 'Ready',
    cpu_capacity INTEGER DEFAULT 4,
    memory_capacity INTEGER DEFAULT 8192,
    region VARCHAR(50) DEFAULT 'us-east-1',
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS pods (
    id SERIAL PRIMARY KEY,
    name VARCHAR(200) NOT NULL,
    namespace VARCHAR(100) DEFAULT 'default',
    status VARCHAR(30) DEFAULT 'Running',
    cpu_usage FLOAT DEFAULT 0,
    memory_usage FLOAT DEFAULT 0,
    node_name VARCHAR(100),
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS deployments (
    id SERIAL PRIMARY KEY,
    name VARCHAR(200) NOT NULL,
    namespace VARCHAR(100) DEFAULT 'default',
    replicas INTEGER DEFAULT 1,
    ready_replicas INTEGER DEFAULT 1,
    image VARCHAR(500),
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS services (
    id SERIAL PRIMARY KEY,
    name VARCHAR(200) NOT NULL,
    namespace VARCHAR(100) DEFAULT 'default',
    type VARCHAR(20) DEFAULT 'ClusterIP',
    cluster_ip VARCHAR(50),
    external_ip VARCHAR(50),
    port INTEGER DEFAULT 80,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS incidents (
    id SERIAL PRIMARY KEY,
    pod_id INTEGER,
    type VARCHAR(100) NOT NULL,
    severity VARCHAR(20) DEFAULT 'medium',
    message TEXT,
    resolved BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT NOW()
);

INSERT INTO nodes (name, status, cpu_capacity, memory_capacity, region) VALUES
('node-prod-01', 'Ready', 8, 16384, 'us-east-1'),
('node-prod-02', 'Ready', 8, 16384, 'us-east-1'),
('node-prod-03', 'Ready', 4, 8192, 'us-west-2'),
('node-staging-01', 'Ready', 4, 8192, 'us-east-1'),
('node-dev-01', 'NotReady', 2, 4096, 'us-east-1')
ON CONFLICT DO NOTHING;

INSERT INTO pods (name, namespace, status, cpu_usage, memory_usage, node_name) VALUES
('api-server-7d4f8b-xkz2p', 'production', 'Running', 0.45, 512, 'node-prod-01'),
('api-server-7d4f8b-mnp3q', 'production', 'Running', 0.38, 480, 'node-prod-02'),
('db-primary-0', 'production', 'Running', 1.2, 2048, 'node-prod-01'),
('db-replica-0', 'production', 'Running', 0.3, 1024, 'node-prod-02'),
('worker-6c9d7f-abc1d', 'production', 'CrashLoopBackOff', 0.0, 0, 'node-prod-03'),
('worker-6c9d7f-def2e', 'production', 'Running', 0.6, 768, 'node-prod-03'),
('nginx-ingress-5b8f-ghi3f', 'ingress-nginx', 'Running', 0.1, 128, 'node-prod-01'),
('prometheus-0', 'monitoring', 'Running', 0.8, 1536, 'node-prod-02'),
('grafana-7c6b-jkl4g', 'monitoring', 'Running', 0.2, 256, 'node-staging-01'),
('frontend-9d5a-mno5h', 'production', 'Running', 0.3, 384, 'node-prod-01')
ON CONFLICT DO NOTHING;

INSERT INTO incidents (pod_id, type, severity, message, resolved) VALUES
(5, 'CrashLoopBackOff', 'critical', 'Container exited with code 1: OOMKilled', false),
(1, 'HighCPU', 'warning', 'CPU usage exceeded 80% for 15 minutes', true),
(3, 'DiskPressure', 'warning', 'PVC usage at 92%', false),
(8, 'SlowQuery', 'medium', 'Prometheus scrape taking over 30s', false)
ON CONFLICT DO NOTHING;