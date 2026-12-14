/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.codec.nativeindex.remote;

import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.util.quantization.OptimizedScalarQuantizer;
import org.opensearch.knn.index.SpaceType;
import org.opensearch.knn.index.vectorvalues.KNNFloatVectorValues;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Base64;
import java.util.Map;

import static org.opensearch.knn.index.codec.util.KNNCodecUtil.initializeVectorValues;

/**
 * Encodes float vectors as 2-bit optimized scalar quantization (OSQ) records for the remote index build upload, in
 * place of raw fp32. This layout is a wire contract with the remote index builder: one fixed-size little-endian record
 * per live doc, in doc order (same order as the doc id blob), holding the
 * {@link OptimizedScalarQuantizer#transposeDibit} codes of
 * {@link OptimizedScalarQuantizer#scalarQuantize} over the dimension padded to a multiple of 64, followed by
 * lowerInterval, upperInterval, additionalCorrection (f32) and quantizedComponentSum (i32).
 *
 * <p>Instances hold per-vector scratch buffers and are not thread-safe: each stream encodes with its own {@link #copy()}.
 */
final class Osq2VectorEncoder {
    static final String SETTING_VALUE = "osq2";
    // Below this the 2-bit codes cost several points of recall, see the remote build design notes
    static final int MIN_DIMENSION = 256;
    private static final byte BITS = 2;

    private final VectorSimilarityFunction similarity;
    private final float[] centroid;
    // Zero interval-optimization iterations: several times cheaper than the default 5, with equal or better recall
    private final OptimizedScalarQuantizer quantizer;
    private final float[] vectorCopy;
    private final byte[] codes;
    private final byte[] packed;

    Osq2VectorEncoder(VectorSimilarityFunction similarity, float[] centroid) {
        this.similarity = similarity;
        this.centroid = centroid;
        this.quantizer = new OptimizedScalarQuantizer(similarity, 0.1f, 0);
        this.vectorCopy = new float[centroid.length];
        this.codes = new byte[OptimizedScalarQuantizer.discretize(centroid.length, 64)];
        this.packed = new byte[codes.length / 8 * BITS];
    }

    /**
     * @return the similarity to quantize for the given remote build space type, or null if that space type is uploaded as fp32
     */
    static VectorSimilarityFunction similarity(Object spaceType) {
        if (SpaceType.L2.getValue().equals(spaceType)) {
            return VectorSimilarityFunction.EUCLIDEAN;
        }
        if (SpaceType.INNER_PRODUCT.getValue().equals(spaceType)) {
            return VectorSimilarityFunction.MAXIMUM_INNER_PRODUCT;
        }
        return null;
    }

    /**
     * Builds an encoder centered on the mean of the given vectors, which must be the ones that will be uploaded.
     * Consumes the vector values in one pass.
     */
    static Osq2VectorEncoder fromVectors(KNNFloatVectorValues vectorValues, VectorSimilarityFunction similarity) throws IOException {
        initializeVectorValues(vectorValues);
        final double[] sum = new double[vectorValues.dimension()];
        long count = 0;
        for (int doc = vectorValues.docId(); doc != DocIdSetIterator.NO_MORE_DOCS; doc = vectorValues.nextDoc()) {
            final float[] vector = vectorValues.getVector();
            for (int i = 0; i < sum.length; i++) {
                sum[i] += vector[i];
            }
            count++;
        }
        final float[] centroid = new float[sum.length];
        for (int i = 0; i < sum.length; i++) {
            centroid[i] = (float) (sum[i] / Math.max(count, 1));
        }
        return new Osq2VectorEncoder(similarity, centroid);
    }

    Osq2VectorEncoder copy() {
        return new Osq2VectorEncoder(similarity, centroid);
    }

    int recordBytes() {
        return packed.length + 3 * Float.BYTES + Integer.BYTES;
    }

    /**
     * Writes the record for {@code vector} at the position of {@code out}, which must be little-endian.
     */
    void encode(float[] vector, ByteBuffer out) {
        // scalarQuantize centers its input in place, and the vector may be the reader's shared buffer
        System.arraycopy(vector, 0, vectorCopy, 0, vectorCopy.length);
        final OptimizedScalarQuantizer.QuantizationResult result = quantizer.scalarQuantize(vectorCopy, codes, BITS, centroid);
        OptimizedScalarQuantizer.transposeDibit(codes, packed);
        out.put(packed)
            .putFloat(result.lowerInterval())
            .putFloat(result.upperInterval())
            .putFloat(result.additionalCorrection())
            .putInt(result.quantizedComponentSum());
    }

    /**
     * @return the {@code vector_encoding} object of the remote build request
     */
    Map<String, Object> toRequestField() {
        final ByteBuffer centroidBytes = ByteBuffer.allocate(centroid.length * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        double centroidDp = 0;
        for (float value : centroid) {
            centroidBytes.putFloat(value);
            centroidDp += (double) value * value;
        }
        return Map.of(
            "type",
            "osq",
            "bits",
            (int) BITS,
            "layout",
            "lucene104_dibit",
            "centroid",
            Base64.getEncoder().encodeToString(centroidBytes.array()),
            "centroid_dp",
            (float) centroidDp
        );
    }
}
