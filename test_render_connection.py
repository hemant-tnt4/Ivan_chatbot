import getpass
import os
import subprocess
import sys

url = getpass.getpass("postgresql://ivan_chatbot_user:waa8Nt1EgWlgihIJtIgedGSxc2dt5eQm@dpg-db92pgk9v7es73ebe94g-a.oregon-postgres.render.com/ivan_chatbot").strip()

print("URL received:", bool(url))
print("Starts with PostgreSQL scheme:", url.startswith(("postgresql://", "postgres://")))

if not url.startswith(("postgresql://", "postgres://")):
    sys.exit("Input rejected. No connection attempted.")

env = os.environ.copy()
env["RENDER_TARGET_DB"] = url

result = subprocess.run(
    [
        "docker", "run", "--rm",
        "-e", "RENDER_TARGET_DB",
        "postgres:16",
        "sh", "-c",
        'psql "$RENDER_TARGET_DB" -c "SELECT tablename FROM pg_tables WHERE schemaname = \'public\' ORDER BY tablename;"'
    ],
    env=env,
    text=True,
    timeout=60,
)

sys.exit(result.returncode)