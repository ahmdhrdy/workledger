"""Persist encrypted doorway face evidence beside immutable business events."""

import sqlalchemy as sa
from alembic import op

revision = "c26d1205face"
down_revision = "b72c9d310ae1"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "door_face_evidence",
        sa.Column(
            "crossing_id", sa.String(36), sa.ForeignKey("door_crossings.id"), primary_key=True
        ),
        sa.Column("company_id", sa.String(36), sa.ForeignKey("companies.id"), nullable=False),
        sa.Column("site_id", sa.String(36), sa.ForeignKey("sites.id"), nullable=False),
        sa.Column("camera_id", sa.String(36), sa.ForeignKey("cameras.id"), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("jpeg", sa.LargeBinary(), nullable=False),
    )
    for column in ("company_id", "site_id", "camera_id"):
        op.create_index("ix_door_face_evidence_" + column, "door_face_evidence", [column])


def downgrade():
    op.drop_table("door_face_evidence")
