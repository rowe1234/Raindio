package com.raindio.vulkan;

import com.raindio.RaindioClientMod;
import com.raindio.client.RaindioKeybinds;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Iterator;
import java.util.Set;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.HalfTransparentBlock;
import net.minecraft.world.level.block.LeavesBlock;
import net.minecraft.world.level.block.StainedGlassBlock;
import net.minecraft.world.level.block.StainedGlassPaneBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.phys.shapes.VoxelShape;

/**
 * Manages per-ChunkSection Triangle BLAS & per-frame TLAS updates for Apple Silicon M3 / M4 / M5+
 * Metal Hardware Ray-Tracing Cores (via RaindioMetalRtBridge).
 *
 * - Incrementally builds nearest-first, inter-section face-culled triangle BLASes up to +-8 chunks (+-128m).
 * - Supports full blocks, leaves, partial VoxelShapes (stairs, slabs, fences, walls, doors, lanterns), and torches.
 * - Tags every triangle with RaindioLpvManager's live Block Texture Atlas paletteId + face normal + leaf/emissive flags.
 * - Completely dormant (zero CPU/GPU cost) on devices without Apple9+ Hardware RT Cores.
 */
public final class RaindioMetalRtManager implements AutoCloseable {
    private static final int CHUNK_RADIUS = 8; // +-128m full geometry hardware RT coverage
    private static final int EVICT_RADIUS = 9;
    private static final int MAX_QUADS_PER_SECTION = 8192;

    // Nearest-first distance-sorted chunk column offsets around the player
    private static final int DIAMETER = CHUNK_RADIUS * 2 + 1; // 17
    private static final int TOTAL_COLS = DIAMETER * DIAMETER; // 289
    private static final int[] SPIRAL_DX = new int[TOTAL_COLS];
    private static final int[] SPIRAL_DZ = new int[TOTAL_COLS];

    static {
        Integer[] order = new Integer[TOTAL_COLS];
        for (int i = 0; i < TOTAL_COLS; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> {
            int ax = (a % DIAMETER) - CHUNK_RADIUS;
            int az = (a / DIAMETER) - CHUNK_RADIUS;
            int bx = (b % DIAMETER) - CHUNK_RADIUS;
            int bz = (b / DIAMETER) - CHUNK_RADIUS;
            return Integer.compare(ax * ax + az * az, bx * bx + bz * bz);
        });
        for (int i = 0; i < TOTAL_COLS; i++) {
            int idx = order[i];
            SPIRAL_DX[i] = (idx % DIAMETER) - CHUNK_RADIUS;
            SPIRAL_DZ[i] = (idx / DIAMETER) - CHUNK_RADIUS;
        }
    }

    // Surface-first vertical priority relative to player's section Y (builds visible horizon & trees FIRST!)
    private static final int[] DY_ORDER = { 0, 1, 2, -1, 3, 4, -2, 5 };
    private static final int TOTAL_SLOTS = DY_ORDER.length * TOTAL_COLS;

    // Reusable direct buffers for JNI zero-copy BLAS upload (max 8192 quads = 16384 tris = 49152 verts)
    private final ByteBuffer vertsScratch = ByteBuffer.allocateDirect(MAX_QUADS_PER_SECTION * 6 * 3 * 4).order(ByteOrder.nativeOrder());
    private final ByteBuffer metaScratch = ByteBuffer.allocateDirect(MAX_QUADS_PER_SECTION * 2 * 4).order(ByteOrder.nativeOrder());
    private final boolean[] occGrid = new boolean[16 * 16 * 16];
    private final BlockPos.MutableBlockPos scratchPos = new BlockPos.MutableBlockPos();
    private int curQuadCount = 0;

    private final Set<Long> builtSections = new HashSet<>(1024);
    private ClientLevel lastLevel = null;
    private int scanCursor = 0;
    private int surfaceColsBuilt = 0;
    private int lastScanPcx = Integer.MIN_VALUE;
    private int lastScanPcz = Integer.MIN_VALUE;
    private int localRefreshTicker = 0;
    private int localRefreshCursor = 0;
    private int activeTlasInstances = 0;
    private boolean initialized = false;
    private boolean active = false;
    private boolean announced = false;

    public boolean isReady() {
        return active && activeTlasInstances > 0;
    }

    public boolean isWarmupComplete() {
        return active && activeTlasInstances >= 64 && surfaceColsBuilt >= 80;
    }

    public boolean isHardwareRtActive() {
        return active;
    }

    public String deviceName() {
        return RaindioMetalRtBridge.deviceName();
    }

    public int activeTlasInstances() {
        return activeTlasInstances;
    }

    public void updateSections(CameraRenderState cameraState, RaindioLpvManager lpv) {
        if (!initialized) {
            initialized = true;
            active = RaindioMetalRtBridge.initIfSupported();
        }
        if (!active || cameraState == null || cameraState.pos == null || lpv == null) {
            return;
        }

        Minecraft mc = Minecraft.getInstance();
        ClientLevel level = mc.level;
        if (level == null) return;

        if (!announced) {
            announced = true;
            RaindioKeybinds.sendChatAndOverlay(
                    mc,
                    "[Raindio] Metal Hardware RT Cores active (" + RaindioMetalRtBridge.deviceName() + ")"
            );
        }

        if (level != lastLevel) {
            lastLevel = level;
            builtSections.clear();
            RaindioMetalRtBridge.clearSections();
            activeTlasInstances = 0;
            scanCursor = 0;
            surfaceColsBuilt = 0;
            lastScanPcx = Integer.MIN_VALUE;
            lastScanPcz = Integer.MIN_VALUE;
        }

        int pcx = ((int) Math.floor(cameraState.pos.x)) >> 4;
        int pcy = ((int) Math.floor(cameraState.pos.y)) >> 4;
        int pcz = ((int) Math.floor(cameraState.pos.z)) >> 4;

        // Prioritize inner spiral surface immediately when moving significantly or teleporting
        if (lastScanPcx == Integer.MIN_VALUE
                || Math.abs(pcx - lastScanPcx) >= 2
                || Math.abs(pcz - lastScanPcz) >= 2) {
            lastScanPcx = pcx;
            lastScanPcz = pcz;
            scanCursor = 0;
        }

        // 1. Evict distant sections beyond +-9 chunks or vertical range
        Iterator<Long> it = builtSections.iterator();
        while (it.hasNext()) {
            long key = it.next();
            int cx = unpackX(key);
            int sy = unpackY(key);
            int cz = unpackZ(key);
            if (Math.abs(cx - pcx) > EVICT_RADIUS || Math.abs(cz - pcz) > EVICT_RADIUS || Math.abs(sy - pcy) > 6) {
                RaindioMetalRtBridge.removeSection(key);
                it.remove();
            }
        }

        boolean warmingUp = surfaceColsBuilt < TOTAL_COLS;
        int maxBuilds = warmingUp ? 8 : 3;
        int maxSlotsToScan = warmingUp ? 128 : 64;
        int buildsThisFrame = 0;

        // 2. Refresh player's immediate 3x3x3 neighborhood round-robin every 10 frames (captures block edits nearby)
        localRefreshTicker++;
        if (localRefreshTicker >= 10) {
            localRefreshTicker = 0;
            int idx = (localRefreshCursor++) % 27;
            int rdx = (idx % 3) - 1;
            int rdy = ((idx / 3) % 3) - 1;
            int rdz = (idx / 9) - 1;
            if (tryBuildSection(level, lpv, pcx + rdx, pcy + rdy, pcz + rdz, true)) {
                buildsThisFrame++;
            }
        }

        // 3. Layer-first spiral build: sweeps surface (pcy) & trees (pcy+1) across +-128m BEFORE deep/high layers!
        int minWorldSY = level.getMinY() >> 4;
        int maxWorldSY = ((level.getMinY() + level.getHeight()) >> 4) - 1;

        for (int step = 0; step < maxSlotsToScan && buildsThisFrame < maxBuilds; step++) {
            int slotIdx = (scanCursor++) % TOTAL_SLOTS;
            int layerIdx = slotIdx / TOTAL_COLS;
            int col = slotIdx % TOTAL_COLS;
            int dx = SPIRAL_DX[col];
            int dz = SPIRAL_DZ[col];
            int cx = pcx + dx;
            int cz = pcz + dz;
            int sy = pcy + DY_ORDER[layerIdx];

            if (sy < minWorldSY || sy > maxWorldSY) continue;

            long key = packKey(cx, sy, cz);
            if (builtSections.contains(key)) continue;

            LevelChunk chunk = level.getChunkSource().getChunkNow(cx, cz);
            if (chunk == null) continue;
            LevelChunkSection[] sections = chunk.getSections();

            int sIdx = level.getSectionIndexFromSectionY(sy);
            if (sIdx < 0 || sIdx >= sections.length) continue;
            LevelChunkSection sec = sections[sIdx];
            if (sec == null || sec.hasOnlyAir()) {
                builtSections.add(key);
                if (layerIdx == 0) surfaceColsBuilt++;
                continue;
            }

            boolean nearPartial = (Math.abs(dx) <= 3 && Math.abs(dz) <= 3);
            if (buildSectionMeshAndUpload(level, sec, lpv, key, cx, sy, cz, nearPartial)) {
                builtSections.add(key);
                if (layerIdx == 0) surfaceColsBuilt++;
                buildsThisFrame++;
            }
        }

        activeTlasInstances = RaindioMetalRtBridge.commitBatchAndRebuildTlasAsync();
    }

    public int kickReflectionRaysAsync(int rayCount, ByteBuffer rayInDirectBuf, int rayTag) {
        if (!isReady()) return -1;
        return RaindioMetalRtBridge.kickTraceAsync(RaindioMetalRtBridge.CHANNEL_REFLECTIONS, rayCount, rayInDirectBuf, rayTag);
    }

    public int harvestReflectionRaysAsync(int rayCount, ByteBuffer hitOutDirectBuf, boolean waitIfPending) {
        if (!isReady()) return -1;
        return RaindioMetalRtBridge.harvestTraceAsync(RaindioMetalRtBridge.CHANNEL_REFLECTIONS, rayCount, hitOutDirectBuf, waitIfPending);
    }

    public int traceReflectionRaysAsync(int rayCount, ByteBuffer rayInDirectBuf, ByteBuffer hitOutDirectBuf, int rayTag) {
        if (!isReady()) return -1;
        return RaindioMetalRtBridge.traceAsync(RaindioMetalRtBridge.CHANNEL_REFLECTIONS, rayCount, rayInDirectBuf, hitOutDirectBuf, rayTag);
    }

    public int traceGiRaysAsync(int rayCount, ByteBuffer rayInDirectBuf, ByteBuffer hitOutDirectBuf, int rayTag) {
        if (!isReady()) return -1;
        return RaindioMetalRtBridge.traceAsync(RaindioMetalRtBridge.CHANNEL_GI_BOUNCE, rayCount, rayInDirectBuf, hitOutDirectBuf, rayTag);
    }

    private boolean tryBuildSection(ClientLevel level, RaindioLpvManager lpv, int cx, int sy, int cz, boolean includePartialShapes) {
        LevelChunk chunk = level.getChunkSource().getChunkNow(cx, cz);
        if (chunk == null) return false;
        int sIdx = level.getSectionIndexFromSectionY(sy);
        LevelChunkSection[] sections = chunk.getSections();
        if (sIdx < 0 || sIdx >= sections.length) return false;
        LevelChunkSection sec = sections[sIdx];
        long key = packKey(cx, sy, cz);
        if (sec == null || sec.hasOnlyAir()) {
            if (builtSections.remove(key)) {
                RaindioMetalRtBridge.removeSection(key);
            }
            return false;
        }
        boolean ok = buildSectionMeshAndUpload(level, sec, lpv, key, cx, sy, cz, includePartialShapes);
        if (ok) builtSections.add(key);
        return ok;
    }

    private static LevelChunkSection getNeighborSection(ClientLevel level, int cx, int sy, int cz) {
        int sIdx = level.getSectionIndexFromSectionY(sy);
        if (sIdx < 0) return null;
        LevelChunk chunk = level.getChunkSource().getChunkNow(cx, cz);
        if (chunk == null) return null;
        LevelChunkSection[] secs = chunk.getSections();
        return (sIdx < secs.length) ? secs[sIdx] : null;
    }

    private static boolean isOpaqueSolidNeighbor(LevelChunkSection nSec, int x, int y, int z) {
        if (nSec == null || nSec.hasOnlyAir()) return false;
        BlockState nst = nSec.getBlockState(x, y, z);
        return !nst.isAir() && nst.getFluidState().isEmpty() && nst.canOcclude() && nst.isSolidRender();
    }

    private boolean buildSectionMeshAndUpload(
            ClientLevel level, LevelChunkSection sec, RaindioLpvManager lpv,
            long key, int cx, int sy, int cz, boolean includePartialShapes
    ) {
        // Pass 1: mark intra-section solid-opaque & leaf occupancy for fast face culling
        for (int y = 0; y < 16; y++) {
            int yOff = y << 8;
            for (int z = 0; z < 16; z++) {
                int yzOff = yOff | (z << 4);
                for (int x = 0; x < 16; x++) {
                    BlockState st = sec.getBlockState(x, y, z);
                    boolean solidOpaque = !st.isAir() && st.getFluidState().isEmpty()
                            && st.canOcclude() && st.isSolidRender();
                    boolean occ = solidOpaque || (!st.isAir() && st.getBlock() instanceof LeavesBlock);
                    occGrid[yzOff | x] = occ;
                }
            }
        }

        // Fetch 6 neighboring ChunkSections once so solid-to-solid chunk seams are completely culled
        LevelChunkSection secPosX = getNeighborSection(level, cx + 1, sy, cz);
        LevelChunkSection secNegX = getNeighborSection(level, cx - 1, sy, cz);
        LevelChunkSection secPosY = getNeighborSection(level, cx, sy + 1, cz);
        LevelChunkSection secNegY = getNeighborSection(level, cx, sy - 1, cz);
        LevelChunkSection secPosZ = getNeighborSection(level, cx, sy, cz + 1);
        LevelChunkSection secNegZ = getNeighborSection(level, cx, sy, cz - 1);

        vertsScratch.clear();
        metaScratch.clear();
        curQuadCount = 0;

        int worldOriginX = cx << 4;
        int worldOriginY = sy << 4;
        int worldOriginZ = cz << 4;

        // Pass 2: emit exposed faces (full blocks, leaves) + collision AABBs (stairs/slabs/fences/lanterns) + torches
        for (int y = 0; y < 16 && curQuadCount < MAX_QUADS_PER_SECTION; y++) {
            int yOff = y << 8;
            for (int z = 0; z < 16 && curQuadCount < MAX_QUADS_PER_SECTION; z++) {
                int yzOff = yOff | (z << 4);
                for (int x = 0; x < 16 && curQuadCount < MAX_QUADS_PER_SECTION; x++) {
                    int idx = yzOff | x;
                    BlockState st = sec.getBlockState(x, y, z);
                    if (st.isAir() || !st.getFluidState().isEmpty()) continue;

                    Block b = st.getBlock();
                    if (occGrid[idx]) {
                        boolean fPosX = (x == 15) ? !isOpaqueSolidNeighbor(secPosX, 0, y, z) : !occGrid[yzOff | (x + 1)];
                        boolean fNegX = (x == 0)  ? !isOpaqueSolidNeighbor(secNegX, 15, y, z) : !occGrid[yzOff | (x - 1)];
                        boolean fPosY = (y == 15) ? !isOpaqueSolidNeighbor(secPosY, x, 0, z) : !occGrid[((y + 1) << 8) | (z << 4) | x];
                        boolean fNegY = (y == 0)  ? !isOpaqueSolidNeighbor(secNegY, x, 15, z) : !occGrid[((y - 1) << 8) | (z << 4) | x];
                        boolean fPosZ = (z == 15) ? !isOpaqueSolidNeighbor(secPosZ, x, y, 0) : !occGrid[yOff | ((z + 1) << 4) | x];
                        boolean fNegZ = (z == 0)  ? !isOpaqueSolidNeighbor(secNegZ, x, y, 15) : !occGrid[yOff | ((z - 1) << 4) | x];
                        if (!fPosX && !fNegX && !fPosY && !fNegY && !fPosZ && !fNegZ) continue;

                        int baseMeta = packBlockMeta(lpv, st, b);
                        emitBoxFaces(x, y, z, x + 1.0f, y + 1.0f, z + 1.0f,
                                fPosX, fNegX, fPosY, fNegY, fPosZ, fNegZ, baseMeta);
                    } else if (includePartialShapes
                            && !(b instanceof StainedGlassBlock)
                            && !(b instanceof StainedGlassPaneBlock)
                            && !(b instanceof HalfTransparentBlock)) {
                        // Partial blockers (stairs, slabs, fences, walls, chests, doors, lanterns) & torches within 48m
                        scratchPos.set(worldOriginX + x, worldOriginY + y, worldOriginZ + z);
                        VoxelShape shape = st.getCollisionShape(level, scratchPos);
                        int baseMeta = packBlockMeta(lpv, st, b);
                        if (!shape.isEmpty()) {
                            final float bx = x;
                            final float by = y;
                            final float bz = z;
                            shape.forAllBoxes((minX, minY, minZ, maxX, maxY, maxZ) -> {
                                if (curQuadCount + 6 > MAX_QUADS_PER_SECTION) return;
                                float x0 = bx + (float) Math.max(0.0, minX);
                                float y0 = by + (float) Math.max(0.0, minY);
                                float z0 = bz + (float) Math.max(0.0, minZ);
                                float x1 = bx + (float) Math.min(1.0, maxX);
                                float y1 = by + (float) Math.min(1.0, maxY);
                                float z1 = bz + (float) Math.min(1.0, maxZ);
                                if (x1 > x0 + 0.01f && y1 > y0 + 0.01f && z1 > z0 + 0.01f) {
                                    emitBoxFaces(x0, y0, z0, x1, y1, z1, true, true, true, true, true, true, baseMeta);
                                }
                            });
                        } else if (st.getLightEmission() > 0 && curQuadCount + 6 <= MAX_QUADS_PER_SECTION) {
                            // Torches / candles / end rods without collision boxes
                            emitBoxFaces(
                                    x + 0.375f, y, z + 0.375f,
                                    x + 0.625f, y + 0.625f, z + 0.625f,
                                    true, true, true, true, true, true, baseMeta
                            );
                        }
                    } else if (st.getLightEmission() > 0 && curQuadCount + 6 <= MAX_QUADS_PER_SECTION) {
                        int baseMeta = packBlockMeta(lpv, st, b);
                        emitBoxFaces(
                                x + 0.375f, y, z + 0.375f,
                                x + 0.625f, y + 0.625f, z + 0.625f,
                                true, true, true, true, true, true, baseMeta
                        );
                    }
                }
            }
        }

        if (curQuadCount == 0) {
            RaindioMetalRtBridge.removeSection(key);
            return true;
        }

        vertsScratch.flip();
        metaScratch.flip();
        return RaindioMetalRtBridge.queueSectionMesh(
                key,
                cx * 16.0f, sy * 16.0f, cz * 16.0f,
                vertsScratch, curQuadCount * 6,
                metaScratch, curQuadCount * 2
        );
    }

    private static int packBlockMeta(RaindioLpvManager lpv, BlockState st, Block b) {
        int palId = lpv.resolveBlockPaletteId(st) & 0x3FF; // bits 0..9
        int isLeafBit = (b instanceof LeavesBlock) ? (1 << 13) : 0; // bit 13
        int em4 = Math.min(15, st.getLightEmission()) << 14; // bits 14..17
        return palId | isLeafBit | em4;
    }

    private void emitBoxFaces(
            float x0, float y0, float z0,
            float x1, float y1, float z1,
            boolean fPosX, boolean fNegX,
            boolean fPosY, boolean fNegY,
            boolean fPosZ, boolean fNegZ,
            int baseMeta
    ) {
        if (fPosX && curQuadCount < MAX_QUADS_PER_SECTION) {
            emitQuad(x1, y0, z0, x1, y1, z0, x1, y1, z1, x1, y0, z1, baseMeta | (0 << 10));
            curQuadCount++;
        }
        if (fNegX && curQuadCount < MAX_QUADS_PER_SECTION) {
            emitQuad(x0, y0, z1, x0, y1, z1, x0, y1, z0, x0, y0, z0, baseMeta | (1 << 10));
            curQuadCount++;
        }
        if (fPosY && curQuadCount < MAX_QUADS_PER_SECTION) {
            emitQuad(x0, y1, z0, x0, y1, z1, x1, y1, z1, x1, y1, z0, baseMeta | (2 << 10));
            curQuadCount++;
        }
        if (fNegY && curQuadCount < MAX_QUADS_PER_SECTION) {
            emitQuad(x0, y0, z1, x0, y0, z0, x1, y0, z0, x1, y0, z1, baseMeta | (3 << 10));
            curQuadCount++;
        }
        if (fPosZ && curQuadCount < MAX_QUADS_PER_SECTION) {
            emitQuad(x1, y0, z1, x1, y1, z1, x0, y1, z1, x0, y0, z1, baseMeta | (4 << 10));
            curQuadCount++;
        }
        if (fNegZ && curQuadCount < MAX_QUADS_PER_SECTION) {
            emitQuad(x0, y0, z0, x0, y1, z0, x1, y1, z0, x1, y0, z0, baseMeta | (5 << 10));
            curQuadCount++;
        }
    }

    private void emitQuad(
            float x0, float y0, float z0,
            float x1, float y1, float z1,
            float x2, float y2, float z2,
            float x3, float y3, float z3,
            int packedMeta
    ) {
        // Triangle 1: (0, 1, 2)
        vertsScratch.putFloat(x0).putFloat(y0).putFloat(z0);
        vertsScratch.putFloat(x1).putFloat(y1).putFloat(z1);
        vertsScratch.putFloat(x2).putFloat(y2).putFloat(z2);
        metaScratch.putInt(packedMeta);
        // Triangle 2: (0, 2, 3)
        vertsScratch.putFloat(x0).putFloat(y0).putFloat(z0);
        vertsScratch.putFloat(x2).putFloat(y2).putFloat(z2);
        vertsScratch.putFloat(x3).putFloat(y3).putFloat(z3);
        metaScratch.putInt(packedMeta);
    }

    private static long packKey(int cx, int sy, int cz) {
        return (((long) cx & 0x3FFFFFL) << 42) | (((long) cz & 0x3FFFFFL) << 20) | ((long) sy & 0xFFFFFL);
    }

    private static int unpackX(long k) { return (int) (k >> 42); }
    private static int unpackZ(long k) { return (int) ((k << 22) >> 42); }
    private static int unpackY(long k) { return (int) ((k << 44) >> 44); }

    @Override
    public void close() {
        builtSections.clear();
        lastLevel = null;
        activeTlasInstances = 0;
        if (active) {
            RaindioMetalRtBridge.shutdown();
            active = false;
        }
        initialized = false;
        announced = false;
        RaindioClientMod.LOGGER.info("[Raindio Metal RT] Closed Apple Silicon Metal Hardware RT manager.");
    }
}
