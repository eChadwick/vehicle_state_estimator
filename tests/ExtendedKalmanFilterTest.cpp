#include <Eigen/Dense>
#include <limits>

#include "ExtendedKalmanFilter.hpp"
#include "ZeroAllocationTestFixture.hpp"
#include "gtest/gtest.h"

namespace {

template <typename ScalarType, int StateDimension>
using StateSpaceVector = Eigen::Matrix<ScalarType, StateDimension, 1>;

template <typename ScalarType, int StateDimension>
using StateSpaceMatrix = Eigen::Matrix<ScalarType, StateDimension, StateDimension>;

template <typename ScalarType, int StateDimension>
struct FilterParams {
    StateSpaceVector<ScalarType, StateDimension> stateVector =
        StateSpaceVector<ScalarType, StateDimension>::Zero();
    StateSpaceMatrix<ScalarType, StateDimension> errorCovarianceMatrix =
        StateSpaceMatrix<ScalarType, StateDimension>::Identity();
    StateSpaceMatrix<ScalarType, StateDimension> processNoiseMatrix =
        StateSpaceMatrix<ScalarType, StateDimension>::Identity();
};

template <typename ScalarType, int StateDimension>
void EXPECT_FILTER_EQ(const ExtendedKalmanFilter<ScalarType, StateDimension>& filter,
                      const FilterParams<ScalarType, StateDimension>& params) {
    EXPECT_TRUE(params.stateVector.isApprox(filter.GetStateVector()));
    EXPECT_TRUE(params.errorCovarianceMatrix.isApprox(filter.GetErrorCovarianceMatrix()));
    EXPECT_TRUE(params.processNoiseMatrix.isApprox(filter.GetProcessNoiseMatrix()));
}

template <typename ScalarType, int StateDimension>
ExtendedKalmanFilter<ScalarType, StateDimension> ExtendedKalmanFilterFromParams(
    FilterParams<ScalarType, StateDimension> params) {
    return ExtendedKalmanFilter<ScalarType, StateDimension>{
        params.stateVector, params.errorCovarianceMatrix, params.processNoiseMatrix};
};

class ExtendedKalmanFilterZeroAllocationTestFixture : public ZeroAllocationTestFixture {
    using ZeroAllocationTestFixture::SetUp;
    using ZeroAllocationTestFixture::TearDown;
};

TEST_F(ExtendedKalmanFilterZeroAllocationTestFixture, TemplatizedScalarTypes) {
    constexpr int StateDimension = 2;

    {
        using ScalarType = double;
        FilterParams<ScalarType, StateDimension> params;
        ExtendedKalmanFilter<ScalarType, StateDimension> uUt =
            ExtendedKalmanFilterFromParams(params);

        EXPECT_FILTER_EQ(uUt, params);
    }

    {
        using ScalarType = float;
        FilterParams<ScalarType, StateDimension> params;
        ExtendedKalmanFilter<ScalarType, StateDimension> uUt =
            ExtendedKalmanFilterFromParams(params);

        EXPECT_FILTER_EQ(uUt, params);
    }
}

TEST_F(ExtendedKalmanFilterZeroAllocationTestFixture, TemplatizedStateDimensions) {
    using ScalarType = double;

    {
        constexpr int StateDimension = 2;
        FilterParams<ScalarType, StateDimension> params;
        ExtendedKalmanFilter<ScalarType, StateDimension> uUt =
            ExtendedKalmanFilterFromParams(params);

        EXPECT_FILTER_EQ(uUt, params);
    }

    {
        constexpr int StateDimension = 3;
        FilterParams<ScalarType, StateDimension> params;
        ExtendedKalmanFilter<ScalarType, StateDimension> uUt =
            ExtendedKalmanFilterFromParams(params);

        EXPECT_FILTER_EQ(uUt, params);
    }
}

TEST(ExtendedKalmanFilterInitTests, InitWithAsymmetricErrorCovarianceIsError) {
    FilterParams<double, 2> params;
    params.errorCovarianceMatrix(1, 0)++;

    EXPECT_THROW(
        {
            try {
                ExtendedKalmanFilterFromParams(params);
            } catch (const std::invalid_argument& e) {
                EXPECT_STREQ(e.what(), KalmanFilterErrors::AsymmetricErrorCovariance);
                throw;
            }
        },
        std::invalid_argument);
}

TEST(ExtendedKalmanFilterInitTests, InitWithAsymmetricProcessNoiseIsError) {
    FilterParams<double, 2> params;
    params.processNoiseMatrix(1, 0)++;

    EXPECT_THROW(
        {
            try {
                ExtendedKalmanFilterFromParams(params);
            } catch (const std::invalid_argument& e) {
                EXPECT_STREQ(e.what(), KalmanFilterErrors::AsymmetricProcessNoise);
                throw;
            }
        },
        std::invalid_argument);
}

TEST(ExtendedKalmanFilterInitTests, InitWithInvalidNumericInputsIsError) {
    const double invalidValues[] = {std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::infinity()};

    for (double badVal : invalidValues) {
        {
            FilterParams<double, 2> params;
            params.stateVector(0) = badVal;

            EXPECT_THROW(
                {
                    try {
                        ExtendedKalmanFilterFromParams(params);
                    } catch (const std::invalid_argument& e) {
                        EXPECT_STREQ(e.what(), KalmanFilterErrors::NonFiniteStateVector);
                        throw;
                    }
                },
                std::invalid_argument);
        }

        {
            FilterParams<double, 2> params;
            params.errorCovarianceMatrix(0, 0) = badVal;

            EXPECT_THROW(
                {
                    try {
                        ExtendedKalmanFilterFromParams(params);
                    } catch (const std::invalid_argument& e) {
                        EXPECT_STREQ(e.what(), KalmanFilterErrors::NonFiniteErrorCovarianceMatrix);
                        throw;
                    }
                },
                std::invalid_argument);
        }

        {
            FilterParams<double, 2> params;
            params.processNoiseMatrix(0, 0) = badVal;

            EXPECT_THROW(
                {
                    try {
                        ExtendedKalmanFilterFromParams(params);
                    } catch (const std::invalid_argument& e) {
                        EXPECT_STREQ(e.what(), KalmanFilterErrors::NonFiniteProcessNoiseMatrix);
                        throw;
                    }
                },
                std::invalid_argument);
        }
    }
}

TEST(ExtendedKalmanFilterInitTests, InitWithNonPositiveSemiDefiniteErrorCovarianceMatrixIsError) {
    {
        FilterParams<double, 2> params;
        params.errorCovarianceMatrix(1, 1) *= -1;

        EXPECT_THROW(
            {
                try {
                    ExtendedKalmanFilterFromParams(params);
                } catch (const std::invalid_argument& e) {
                    EXPECT_STREQ(e.what(),
                                 KalmanFilterErrors::NonPositiveSemiDefiniteErrorCovariance);
                    throw;
                }
            },
            std::invalid_argument);
    }

    {
        FilterParams<double, 2> params;
        params.errorCovarianceMatrix << 1.0, 5.0, 5.0, 1.0;

        EXPECT_THROW(
            {
                try {
                    ExtendedKalmanFilterFromParams(params);
                } catch (const std::invalid_argument& e) {
                    EXPECT_STREQ(e.what(),
                                 KalmanFilterErrors::NonPositiveSemiDefiniteErrorCovariance);
                    throw;
                }
            },
            std::invalid_argument);
    }
}

TEST(ExtendedKalmanFilterInitTests, InitWithNonPositiveSemiDefiniteProcessNoiseMatrixIsError) {
    {
        FilterParams<double, 2> params;
        params.processNoiseMatrix(1, 1) *= -1;

        EXPECT_THROW(
            {
                try {
                    ExtendedKalmanFilterFromParams(params);
                } catch (const std::invalid_argument& e) {
                    EXPECT_STREQ(e.what(), KalmanFilterErrors::NonPositiveSemiDefiniteProcessNoise);
                    throw;
                }
            },
            std::invalid_argument);
    }

    {
        FilterParams<double, 2> params;
        params.processNoiseMatrix << 1.0, 5.0, 5.0, 1.0;

        EXPECT_THROW(
            {
                try {
                    ExtendedKalmanFilterFromParams(params);
                } catch (const std::invalid_argument& e) {
                    EXPECT_STREQ(e.what(), KalmanFilterErrors::NonPositiveSemiDefiniteProcessNoise);
                    throw;
                }
            },
            std::invalid_argument);
    }
}

}  // namespace