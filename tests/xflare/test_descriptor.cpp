#include <gtest/gtest.h>

#include "../test_instance.h"
#include "../../src/core/pk_math.h"
#include "../../src/xflare/descriptors/descriptor.h"
#include "test_descriptors.h"


// Stored descriptor values are rounded to the storage precision
#if defined(PK_XFLARE_LOWPREC_DESC_VALS) && (PK_XFLARE_LOWPREC_DESC_VALS == 32)
	#define EXPECT_DESC_EQ EXPECT_FLOAT_EQ
#else
	#define EXPECT_DESC_EQ EXPECT_DOUBLE_EQ
#endif



// ------------------------------------------------------------
// Mocking the DescriptorValues
// ------------------------------------------------------------

// Manually build DescriptorValues with dummy data to test the ClusterDescriptor logic
CXF_DescriptorValues create_mock_descriptor_values() {

	CXF_DescriptorValues desc_val(g_IN, nullptr);

	desc_val.m_n_types = 2; // e.g., H and O
	desc_val.m_n_descriptors = 3; // Feature vector length of 3

	// Populate type counts
	desc_val.m_n_clusters_by_type = {2, 3}; // 2 clusters of type 0, 3 clusters of type 1
	desc_val.m_cumulative_type_count = {0, 2, 5}; // Type 0 starts at 0, Type 1 at 2, Total 5
	desc_val.m_n_clusters = 5;

	// Create dummy data for Type 0 (2 clusters, 3 features each)
	CPKLAMatrixD desc_type0(g_IN, 2, 3);
	desc_type0(0, 0) = 1.1; desc_type0(0, 1) = 1.2; desc_type0(0, 2) = 1.3; // Cluster 0
	desc_type0(1, 0) = 2.1; desc_type0(1, 1) = 2.2; desc_type0(1, 2) = 2.3; // Cluster 1

	CPKLAVectorD norms_type0(g_IN, 2);
	norms_type0(0) = 10.0; norms_type0(1) = 20.0;

	CPKLAVectorD cutoffs_type0(g_IN, 2);
	cutoffs_type0(0) = 1.0; cutoffs_type0(1) = 1.0;

	// Create dummy data for Type 1 (3 clusters, 3 features each)
	CPKLAMatrixD desc_type1(g_IN, 3, 3);
	desc_type1(0, 0) = 3.1; desc_type1(0, 1) = 3.2; desc_type1(0, 2) = 3.3; // Cluster 2
	desc_type1(1, 0) = 4.1; desc_type1(1, 1) = 4.2; desc_type1(1, 2) = 4.3; // Cluster 3
	desc_type1(2, 0) = 5.1; desc_type1(2, 1) = 5.2; desc_type1(2, 2) = 5.3; // Cluster 4

	CPKLAVectorD norms_type1(g_IN, 3);
	norms_type1(0) = 30.0; norms_type1(1) = 40.0; norms_type1(2) = 50.0;

	CPKLAVectorD cutoffs_type1(g_IN, 3);
	cutoffs_type1(0) = 1.0; cutoffs_type1(1) = 1.0; cutoffs_type1(2) = 1.0;

	desc_val.m_descriptors = {desc_from_d(desc_type0), desc_from_d(desc_type1)};
	desc_val.m_descriptor_norms = {norms_type0, norms_type1};
	desc_val.m_cutoff_values = {cutoffs_type0, cutoffs_type1};

	return desc_val;
}


// ------------------------------------------------------------
// Testing ClusterDescriptor extraction
// ------------------------------------------------------------

TEST(ClusterDescriptorTest, AddAllClusters) {
	CXF_DescriptorValues mock_desc_val = create_mock_descriptor_values();

	// The constructor ClusterDescriptor(desc_val) calls add_all_clusters
	CXF_ClusterDescriptor clstr_desc(g_IN, mock_desc_val);

	EXPECT_EQ(clstr_desc.m_n_types, 2);
	EXPECT_EQ(clstr_desc.m_n_descriptors, 3);
	EXPECT_EQ(clstr_desc.m_n_clusters, 5);

	// Verify type counts
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[0], 2);
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[1], 3);

	// Verify data copied correctly (check Cluster 1 from Type 0)
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[0](1, 0), 2.1);
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[0](1, 2), 2.3);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[0](1), 20.0);

	// Verify data copied correctly (check Cluster 4 from Type 1)
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](2, 0), 5.1);
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](2, 2), 5.3);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[1](2), 50.0);
}


TEST(ClusterDescriptorTest, AddClustersByIndex) {
	CXF_DescriptorValues mock_desc_val = create_mock_descriptor_values();

	// Extract absolute clusters 1 (Type 0) and 3, 4 (Type 1)
	std::vector<int> target_clusters = {1, 3, 4};

	CXF_ClusterDescriptor clstr_desc(g_IN, mock_desc_val, target_clusters);

	EXPECT_EQ(clstr_desc.m_n_clusters, 3);

	// Type 0 should now only have 1 cluster, Type 1 should have 2
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[0], 1);
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[1], 2);

	// Verify the data mapped correctly
	// The new index 0 of Type 0 should be the old Cluster 1
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[0](0, 0), 2.1);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[0](0), 20.0);

	// The new index 0 of Type 1 should be the old Cluster 3
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](0, 0), 4.1);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[1](0), 40.0);

	// The new index 1 of Type 1 should be the old Cluster 4
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](1, 0), 5.1);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[1](1), 50.0);
}


TEST(ClusterDescriptorTest, AddClustersByType) {
	CXF_DescriptorValues mock_desc_val = create_mock_descriptor_values();

	CXF_ClusterDescriptor clstr_desc(g_IN);

	// Extract:
	// - Type 0: relative cluster index 1 (which has feature 2.1 and norm 20.0)
	// - Type 1: relative cluster indices 0 and 2 (features 3.1, 5.1 and norms 30.0, 50.0)
	std::vector<std::vector<int>> clusters_types = {
		{1},      // Specific clusters for Type 0
		{0, 2}    // Specific clusters for Type 1
	};

	clstr_desc.add_clusters_by_type(mock_desc_val, clusters_types);

	// Verify overall counts
	EXPECT_EQ(clstr_desc.m_n_clusters, 3);
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[0], 1);
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[1], 2);

	// Verify Type 0
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[0](0, 0), 2.1);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[0](0), 20.0);

	// Verify Type 1, first extracted cluster
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](0, 1), 3.2);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[1](0), 30.0);

	// Verify Type 1, second extracted cluster
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](1, 1), 5.2);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[1](1), 50.0);
}


TEST(ClusterDescriptorTest, AddClustersRepeatedly) {
	CXF_DescriptorValues mock_desc_val = create_mock_descriptor_values();

	CXF_ClusterDescriptor clstr_desc(g_IN);

	// Add cluster 0 (Type 0)
	clstr_desc.add_clusters(mock_desc_val, {0});
	EXPECT_EQ(clstr_desc.m_n_clusters, 1);

	// Type 0 should have 1 cluster (Cluster 0)
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[0], 1);
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[0](0, 0), 1.1);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[0](0), 10.0);

	// Add cluster 4 (Type 1)
	clstr_desc.add_clusters(mock_desc_val, {4});
	EXPECT_EQ(clstr_desc.m_n_clusters, 2);

	// Type 1 should have 1 cluster (Cluster 4)
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[1], 1);
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](0, 0), 5.1);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[1](0), 50.0);

	// Add cluster 3 (Type 1)
	clstr_desc.add_clusters(mock_desc_val, {3});
	EXPECT_EQ(clstr_desc.m_n_clusters, 3);

	// Type 1 should have 2 clusters now (Cluster 4 and 3)
	EXPECT_EQ(clstr_desc.m_n_clusters_by_type[1], 2);
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](0, 0), 5.1);
	EXPECT_DESC_EQ((double)clstr_desc.m_descriptors[1](1, 0), 4.1);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[1](0), 50.0);
	EXPECT_DOUBLE_EQ(clstr_desc.m_descriptor_norms[1](1), 40.0);
}
