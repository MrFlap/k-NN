/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.memoryoptsearch;

import lombok.SneakyThrows;
import org.apache.lucene.store.ByteBuffersDataOutput;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class FaissIndexTestUtils {
    @SneakyThrows
    public static byte[] readResourceBytes(final String relativePath) {
        return Files.readAllBytes(Path.of(FaissIndexTestUtils.class.getClassLoader().getResource(relativePath).toURI()));
    }

    /**
     * Turns a FAISS IxMp HNSW file with fp32 flat storage (IxF2/IxFI) into the file faiss writes for the same index with
     * IO_FLAG_SKIP_STORAGE, as the remote builder does for skip_stored_vectors: the storage section, which ends where the
     * id map (its length, then one int64 id per vector) starts, becomes faiss's "null".
     */
    public static byte[] withoutFloatStorage(final byte[] faissFile, final int numVectors, final int dimension) {
        final int idMapStart = faissFile.length - Long.BYTES * (numVectors + 1);
        // index type, common header, codes length, codes
        final int storageSize = 4 + makeCommonHeader(dimension, numVectors, true).length + Long.BYTES + numVectors * dimension
            * Float.BYTES;
        final int storageStart = idMapStart - storageSize;
        final String storageType = new String(faissFile, storageStart, 4, StandardCharsets.US_ASCII);
        if (storageType.equals("IxF2") == false && storageType.equals("IxFI") == false) {
            throw new IllegalArgumentException("Expected fp32 flat storage before the id map, got [" + storageType + "]");
        }
        final ByteBuffersDataOutput output = new ByteBuffersDataOutput();
        output.writeBytes(faissFile, 0, storageStart);
        output.writeBytes("null".getBytes(StandardCharsets.US_ASCII), 0, 4);
        output.writeBytes(faissFile, idMapStart, faissFile.length - idMapStart);
        return output.toArrayCopy();
    }

    public static byte[] makeCommonHeader(final int dimension, final long totalNumberOfVectors, final boolean l2MetricType) {
        final ByteBuffersDataOutput output = new ByteBuffersDataOutput();
        // Dimension
        output.writeInt(dimension);
        // #vectorrs
        output.writeLong(totalNumberOfVectors);

        // Write two dummy fields
        output.writeLong(0);
        output.writeLong(0);

        // isTrained = False
        output.writeByte((byte) 0);

        // Metric type
        output.writeInt(l2MetricType ? 1 : 0);

        return output.toArrayCopy();
    }

    public static byte[] makeBinaryCommonHeader(final int dimension, final int codeSize, final long totalNumberOfVectors) {
        final ByteBuffersDataOutput output = new ByteBuffersDataOutput();
        // Dimension
        output.writeInt(dimension);
        // Code size
        output.writeInt(codeSize);
        // #vectors
        output.writeLong(totalNumberOfVectors);

        // Two dummy fields: is_trained, metric_type
        output.writeByte((byte) 0);
        output.writeInt((byte) 0);

        return output.toArrayCopy();
    }
}
