import sys
sys.path.insert(0, ".")
from app.admin.auth import hash_password, verify_password
from app.admin import router as admin_module
pw = hash_password("testpassword123")
ok = verify_password("testpassword123", pw)
fail = verify_password("wrongpassword", pw)
assert ok, "verify correct password failed"
assert not fail, "verify wrong password should fail"
print("All admin auth checks passed!")
