#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/lead-source-decision-console}"
DB_NAME="${DB_NAME:-lead_quality_dashboard}"
DB_USER="${DB_USER:-leadapp}"

if [ -z "${DB_PASSWORD:-}" ]; then
  printf "Enter MySQL password to create for user '%s': " "$DB_USER"
  stty -echo
  read -r DB_PASSWORD
  stty echo
  printf "\n"
fi

if [ -z "$DB_PASSWORD" ]; then
  echo "DB_PASSWORD cannot be empty." >&2
  exit 1
fi

if ! command -v apt >/dev/null 2>&1; then
  echo "This bootstrap script is written for Ubuntu/Debian EC2 instances that use apt." >&2
  exit 1
fi

echo "Installing OS packages..."
sudo apt update
sudo apt install -y software-properties-common curl unzip rsync git nginx mysql-server

if ! command -v python3.11 >/dev/null 2>&1; then
  echo "Installing Python 3.11 from deadsnakes PPA..."
  sudo add-apt-repository -y ppa:deadsnakes/ppa
  sudo apt update
  sudo apt install -y python3.11 python3.11-venv python3.11-dev
else
  sudo apt install -y python3.11-venv python3.11-dev
fi

echo "Starting MySQL and Nginx..."
sudo systemctl enable --now mysql
sudo systemctl enable --now nginx

echo "Creating MySQL database and application user..."
sudo mysql <<SQL
CREATE DATABASE IF NOT EXISTS \`$DB_NAME\`
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;

CREATE USER IF NOT EXISTS '$DB_USER'@'localhost'
IDENTIFIED BY '$DB_PASSWORD';

ALTER USER '$DB_USER'@'localhost'
IDENTIFIED BY '$DB_PASSWORD';

GRANT ALL PRIVILEGES ON \`$DB_NAME\`.* TO '$DB_USER'@'localhost';
FLUSH PRIVILEGES;
SQL

echo "Creating application directory and persistent runtime folders..."
sudo mkdir -p "$APP_DIR"
sudo chown -R "$(id -u):$(id -g)" "$APP_DIR"
mkdir -p "$APP_DIR/data/uploads" "$APP_DIR/data/processed" "$APP_DIR/data/validation_reports" "$APP_DIR/logs" "$APP_DIR/.streamlit"
touch "$APP_DIR/logs/app.log"

cat > "$APP_DIR/.env" <<ENV
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=$DB_USER
MYSQL_PASSWORD=$DB_PASSWORD
MYSQL_DATABASE=$DB_NAME
ENV
chmod 600 "$APP_DIR/.env"

cat > "$APP_DIR/.streamlit/config.toml" <<'TOML'
[server]
headless = true
address = "127.0.0.1"
port = 8501
maxUploadSize = 200
enableCORS = false
enableXsrfProtection = true

[client]
toolbarMode = "viewer"

[theme]
base = "light"
primaryColor = "#0284c7"
backgroundColor = "#f4f9ff"
secondaryBackgroundColor = "#e0f2fe"
textColor = "#0f172a"
font = "sans serif"
TOML

echo "Configuring Nginx reverse proxy on port 80..."
sudo tee /etc/nginx/sites-available/lead-dashboard > /dev/null <<NGINX
server {
    listen 80;
    server_name _;

    client_max_body_size 200M;

    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;

        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;

        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection "upgrade";

        proxy_read_timeout 86400;
    }
}
NGINX

sudo ln -sf /etc/nginx/sites-available/lead-dashboard /etc/nginx/sites-enabled/lead-dashboard
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl restart nginx

cat <<DONE

Bootstrap complete.

Next steps:
1. Push the project to GitHub.
2. Add GitHub repository secrets: EC2_HOST, EC2_USER, EC2_SSH_PRIVATE_KEY.
3. Push to main or run the Deploy workflow manually.
4. Open http://YOUR_EC2_PUBLIC_IP after the workflow succeeds.

Runtime data will stay on EC2:
- $APP_DIR/.env
- $APP_DIR/data/uploads
- $APP_DIR/data/processed
- $APP_DIR/data/validation_reports
- $APP_DIR/logs
- MySQL database: $DB_NAME
DONE
