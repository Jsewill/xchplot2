package org.xchplot2.switchboard;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.view.View;

// Three labeled stations. A solid connection means membership, never proof
// validity. The small activity marks light up only while a task is running.
final class RouteView extends View {
    static final int INK = 0xff0c1224, TEXT = 0xfff9f5e9, MUTED = 0xffaab6d2;
    static final int MINT = 0xff5cebd3, AMBER = 0xffffc940, ORANGE = 0xffff704a;
    private static final int LAVENDER = 0xffc2a7ff, LINE = 0xff374462;
    private final Paint pen = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF rect = new RectF();
    private final Path path = new Path();
    private boolean linked, busy;

    RouteView(Context context) {
        super(context);
        pen.setStrokeCap(Paint.Cap.ROUND);
        pen.setStrokeJoin(Paint.Join.ROUND);
        pen.setTypeface(Typeface.MONOSPACE);
        pen.setTextAlign(Paint.Align.CENTER);
        pen.setTextSize(10);
        setImportantForAccessibility(IMPORTANT_FOR_ACCESSIBILITY_NO);
    }

    void update(boolean connected, boolean working) {
        if (linked == connected && busy == working) return;
        linked = connected;
        busy = working;
        invalidate();
    }

    private void stroke(int color, float width) {
        pen.setStyle(Paint.Style.STROKE);
        pen.setStrokeWidth(width);
        pen.setColor(color);
    }

    private void label(Canvas c, String text, float x) {
        pen.setStyle(Paint.Style.FILL);
        pen.setColor(MUTED);
        c.drawText(text, x, 78, pen);
    }

    private void box(Canvas c, float x, float y, float w, float h, float r) {
        rect.set(x, y, x+w, y+h);
        c.drawRoundRect(rect, r, r, pen);
    }

    @Override protected void onDraw(Canvas c) {
        float scale = Math.min(getWidth()/312f, getHeight()/88f);
        if (scale <= 0) return;
        c.translate((getWidth() - 312*scale)/2, (getHeight() - 88*scale)/2);
        c.scale(scale, scale);
        pen.setStyle(Paint.Style.FILL);
        pen.setColor(0xff283452);
        for (int y = 6; y < 64; y += 10)
            for (int x = 6; x < 308; x += 10) c.drawCircle(x, y, 0.9f, pen);

        stroke(linked ? MINT : LINE, 3);
        c.drawLine(48, 34, 132, 34, pen);
        c.drawLine(180, 34, 206, 34, pen);
        for (int i=-1; i<=1; i++) {
            stroke(linked ? (i < 0 ? MINT : i == 0 ? AMBER : ORANGE) : LINE, 2.4f);
            path.reset();
            path.moveTo(206, 34);
            path.cubicTo(222, 34, 220, 34+i*15, 236, 34+i*15);
            path.lineTo(253, 34+i*15);
            c.drawPath(path, pen);
        }
        stroke(LAVENDER, 2);
        box(c, 20, 10, 28, 48, 5);
        c.drawLine(30, 53, 38, 53, pen);
        c.drawLine(31, 15, 37, 15, pen);
        stroke(busy ? MINT : LAVENDER, 2.6f);
        path.reset();
        path.moveTo(27, 35); path.lineTo(30, 35); path.lineTo(33, 27);
        path.lineTo(36, 40); path.lineTo(39, 32); path.lineTo(42, 32);
        c.drawPath(path, pen);
        stroke(TEXT, 1.6f);
        box(c, 132, 10, 48, 48, 9);
        for (int n : new int[]{1, -1}) {
            stroke(n > 0 ? ORANGE : MINT, 5);
            path.reset();
            path.moveTo(142, 34-n*12); path.lineTo(147, 34-n*12);
            path.lineTo(165, 34+n*12); path.lineTo(170, 34+n*12);
            c.drawPath(path, pen);
        }
        for (int x : new int[]{87, 156, 206}) {
            pen.setStyle(Paint.Style.FILL);
            pen.setColor(INK);
            c.drawCircle(x, 34, 4, pen);
            stroke(x == 156 || linked ? TEXT : MUTED, 1.8f);
            c.drawCircle(x, 34, 4, pen);
        }
        for (int i=0; i<3; i++) {
            stroke(TEXT, 1.5f);
            box(c, 253, 13+15*i, 45, 12, 3);
            stroke(MUTED, 1.2f);
            c.drawLine(259, 19+15*i, 276, 19+15*i, pen);
            pen.setStyle(Paint.Style.FILL);
            pen.setColor(busy ? MINT : MUTED);
            c.drawCircle(291, 19+15*i, 2, pen);
        }
        label(c, "PHONE", 34);
        label(c, "PLOTTER", 156);
        label(c, "DRIVES", 275);
    }
}
