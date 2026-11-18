pipeline {
    agent any

    parameters {
        booleanParam(name: 'RUN_EVAL', defaultValue: false, description: 'Run evaluation stage')
        choice(
            name: 'BOARD_TYPE',
            choices: ["any", "i.mx8mp-frdm-bj", "i.mx95-frdm-b1"],
            description: 'Choose board type to run board part on:'
        )
        string(
            name: 'TEST_MODEL_NAME',
            defaultValue: '',
            description: 'Override test model name (leave empty for default from config)'
        )
        string(
            name: 'TEST_QWEN_VL_MODEL_NAME',
            defaultValue: '',
            description: 'Override QwenVL test model name (leave empty for default from config)'
        )
        string(
            name: 'PYTEST_TEST_FILE',
            defaultValue: '',
            description: 'Optional pytest file/node prefix to run (e.g. tests/test_main.py)'
        )
        string(
            name: 'PYTEST_TEST_CASE',
            defaultValue: '',
            description: 'Optional pytest case selector appended to file (e.g. test_completion or TestClass::test_x)'
        )
    }

    options {
        lock(
            variable: 'RESOURCES',
            extra: [[
                label: (!params.BOARD_TYPE || params.BOARD_TYPE == 'any') ?
                    'i.mx8mp-frdm-bj || i.mx95-frdm-b1' : params.BOARD_TYPE,
                resource: null,
                quantity: 1
            ]],
            resource: null
        )
        timestamps()
        timeout(time: 4, unit: 'HOURS')
    }

    environment {
        TARGET_USER = "root"
        PROJECT = "eiq-aaf"
        COMPONENT = "connector"
        APP_DIR = "/${TARGET_USER}/${PROJECT}/${COMPONENT}/${BUILD_NUMBER}"
        SUBPROJECT = "${PROJECT}-${COMPONENT}"
        ARCH = "arm64"
        SSH_OPTS = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 -o ServerAliveInterval=60"
        ALLOW_CONCURRENT_BUILDS = allowConcurrentBuilds()
        // Force CI/CD to replicate behaviour of install.sh, which is to always use 3.12, whether native or downloaded by uv.
        UV_PYTHON = "3.12"
        UV_PYTHON_PREFERENCE = "only-managed"
        UV_PYTHON_DOWNLOADS = "automatic"
    }

    stages {

        stage('Setup Environment') {
            steps {
                script {
                    env.TARGET_IP = env.RESOURCES0_IP
                    echo "Locked resource IP: ${env.TARGET_IP}"

                    // Test connectivity
                    sh """
                        ssh ${SSH_OPTS} ${TARGET_USER}@${TARGET_IP} "echo 'Board connection successful'" || {
                            echo "ERROR: Cannot connect to board at ${TARGET_IP}"
                            exit 1
                        }
                    """

                    sh "rm -r logs/* || true"
                }
            }
        }

        stage('Create archive') {
            steps {
                sh '''
                    git archive HEAD -o ${SUBPROJECT}_${BUILD_NUMBER}.tar.gz
                '''
            }
        }

        stage('Deploy to Target') {
            steps {
                script {
                    remoteExec("mkdir -p ${APP_DIR}")
                    remoteCopy("${SUBPROJECT}_${BUILD_NUMBER}.tar.gz", "${APP_DIR}/")
                }
            }
        }

        stage('Extract and Setup') {
            steps {
                script {
                    remoteExec("""
                        cd ${APP_DIR}
                        tar -xzf ${SUBPROJECT}_${BUILD_NUMBER}.tar.gz
                        rm ${SUBPROJECT}_${BUILD_NUMBER}.tar.gz
                        uv sync --reinstall --dev
                    """)

                }
            }
        }

        stage('Run Tests') {
            steps {
                script {
                    def testExitCode = 0
                    def envVars = buildEnvVars()
                    def pytestSelectionPosargs = buildPytestSelectionPosargs()
                    def embeddingCache = "/${TARGET_USER}/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"

                    try {
                        sh "mkdir -p logs/"

                        remoteExec("""
                            set -eo pipefail
                            cd ${APP_DIR}
                            if [ -d '${embeddingCache}' ] && find -L '${embeddingCache}' -type f -name config.json -print -quit | grep -q .; then
                                echo 'Found cached all-MiniLM-L6-v2 snapshot; enabling Hugging Face offline mode'
                                export HF_HUB_OFFLINE=1
                                export TRANSFORMERS_OFFLINE=1
                            else
                                echo 'No cached all-MiniLM-L6-v2 snapshot found; keeping existing network settings'
                            fi
                            ${envVars}uv run tox -e built --recreate --result-json test-results/tox-result.json${pytestSelectionPosargs} 2>&1 | tee tox-output.log
                        """)
                    } catch (Exception e) {
                        testExitCode = 1
                        echo "Tests failed: ${e.message}"
                    } finally {
                        // Collect all test artifacts
                        collectTestArtifacts()

                        // Cleanup
                        killConnector()

                        if (testExitCode != 0) {
                            error("Tests failed")
                        }
                    }
                }
            }
        }

        stage('Run eval') {
            when {
                expression { params.RUN_EVAL == true }
            }
            steps {
                script {
                    def envVars = ""
                    if (params.TEST_MODEL_NAME) {
                        envVars += "EVAL_MODEL='${params.TEST_MODEL_NAME}' "
                    }

                    remoteExec("""
                        cd ${APP_DIR}
                        ${envVars}uv run tox -e eval
                    """)

                    remoteCopy(
                        "${APP_DIR}/test-results/bfcl_v4.json",
                        "logs/bfcl_v4_${BUILD_NUMBER}.json",
                        true // from remote
                    )
                }
            }
        }

        stage('Build Deb') {
            steps {
                script {
                    sh "make configure"
                    sh "make build"
                }
            }
        }

        stage('Deploy Deb to Board') {
            steps {
                script {
                    def debFile = sh(
                        script: "ls build/deb/*.deb | head -n 1",
                        returnStdout: true
                    ).trim()

                    def debFileName = sh(
                        script: "basename ${debFile}",
                        returnStdout: true
                    ).trim()

                    echo "Found .deb file: ${debFileName}"

                    archiveArtifacts artifacts: "${debFile}", fingerprint: true

                    remoteCopy(
                        debFile,
                        "${APP_DIR}/${debFileName}"
                    )

                    remoteExec("""
                        cd ${APP_DIR}
                        dpkg -P --force-depends --force-remove-reinstreq eiq-aaf-connector || true
                        rm -rf /usr/share/eiq/aaf-connector/venv || true
                        dpkg -i ${debFileName}
                    """)
                }
            }
        }

        stage('Basic test on deb') {
            steps {
                script {



                    try {
                        remoteExec("""
                            cd ${APP_DIR}
                            cat > update_config.py << 'PYTHON_EOF'
import json

with open('/usr/share/eiq/aaf-connector/server_config.json', 'r') as f:
    config = json.load(f)

for entry in config['available_models']:
    if entry.get('name') == 'qwen2_5-7b':
        entry['enabled'] = True

with open('/usr/share/eiq/aaf-connector/server_config.json', 'w') as f:
    json.dump(config, f, indent=2)
PYTHON_EOF
                            python3 update_config.py
                            rm update_config.py
                        """)

                        // Start connector in background with proper detachment
                        remoteExec("""
                            source /usr/share/eiq/aaf-connector/venv/bin/activate
                            nohup connector </dev/null >${APP_DIR}/connector.log 2>&1 &
                            disown
                            sleep 10
                        """)

                        // Wait for connector to be ready
                        remoteExec("""
                            timeout 360 bash -c 'until curl -s http://127.0.0.1:8000/v1/models > /dev/null; do sleep 5; done' || {
                                echo "Connector failed to start within 300 seconds"
                                exit 1
                            }
                        """)

                        sh """
                            cat > test_request.json << 'JSONEOF'
{
  "model": "qwen2_5-7b",
  "messages": [
    {
      "role": "user",
      "content": "Who are you?"
    }
  ]
}
JSONEOF
                        """

                        remoteCopy("test_request.json", "${APP_DIR}/test_request.json")

                        // Send test request
                        remoteExec("""
                            curl -H 'Content-Type: application/json' -d @${APP_DIR}/test_request.json -X POST http://127.0.0.1:8000/v1/chat/completions
                        """)
                    } finally {
                        // Always stop connector after test
                        killConnector()

                        // Optionally collect connector logs
                        remoteCopy(
                            "${APP_DIR}/connector.log",
                            "logs/connector_deb_test_${BUILD_NUMBER}.log",
                            true
                        )
                    }
                }
            }
        }

        stage('Static Analysis') {
            steps {
                script {
                    sh "mkdir -p logs"

                    sh '''
                        uv add --dev ./deps/optimum_ara-1.1.1-py3-none-any.whl
                        uv sync --dev
                    '''

                    def analysisExitCode = 0

                    // Run Ruff lint with JUnit output
                    def ruffLintResult = sh(
                        script: '''
                            uv run ruff check src/ tests/ \
                                --output-format=sarif \
                                --output-file=logs/ruff-lint.sarif
                        ''',
                        returnStatus: true
                    )

                    // Run Ruff format check
                    def ruffFormatResult = sh(
                        script: '''
                            uv run ruff format --check src/ tests/ > logs/ruff-format.txt 2>&1
                        ''',
                        returnStatus: true
                    )

                    // Run ty type check
                    def tyResult = sh(
                        script: '''
                            uv run ty check src/ > logs/ty-check.txt 2>&1
                        ''',
                        returnStatus: true
                    )

                    // Generate summary
                    sh '''
                        echo "=== Static Analysis Summary ===" > logs/static-analysis-summary.txt
                        echo "" >> logs/static-analysis-summary.txt

                        echo "Ruff Lint:" >> logs/static-analysis-summary.txt
                        uv run ruff check src/ tests/ --statistics >> logs/static-analysis-summary.txt 2>&1 || true
                        echo "" >> logs/static-analysis-summary.txt

                        echo "Ruff Format:" >> logs/static-analysis-summary.txt
                        if [ -s logs/ruff-format.txt ]; then
                            echo "Files need formatting:" >> logs/static-analysis-summary.txt
                            cat logs/ruff-format.txt >> logs/static-analysis-summary.txt
                        else
                            echo "All files properly formatted" >> logs/static-analysis-summary.txt
                        fi
                        echo "" >> logs/static-analysis-summary.txt

                        echo "Type Check (ty):" >> logs/static-analysis-summary.txt
                        cat logs/ty-check.txt >> logs/static-analysis-summary.txt
                    '''

                    // Print summary to console
                    sh "cat logs/static-analysis-summary.txt"
                    sh "git checkout pyproject.toml uv.lock"

                    // FIXME: To be enabled later, when we start enforcing the rules

                    // Determine if we should fail
                    // if (ruffLintResult != 0) {
                    //     echo "WARNING: Ruff lint found issues"
                    //     analysisExitCode = 1
                    // }
                    // if (ruffFormatResult != 0) {
                    //     echo "WARNING: Ruff format check failed - some files need formatting"
                    //     analysisExitCode = 1
                    // }
                    // if (tyResult != 0) {
                    //     echo "WARNING: ty type check found issues"
                    // }

                    // // Fail the stage if there are issues
                    // if (analysisExitCode != 0) {
                    //     unstable("Static analysis found issues")
                    // }
                }
            }
        }
    }

    post {
        always {
            script {
                sh "rm -f ${SUBPROJECT}_${BUILD_NUMBER}.tar.gz"

                if (params.RUN_EVAL) {
                    sh "cat logs/bfcl_v4_${BUILD_NUMBER}.json || true"
                }

                // Log configuration
                echo "Test Configuration:"
                echo "  Model: ${params.TEST_MODEL_NAME ?: 'qwen2_5-7b (default)'}"
                echo "  VL Model: ${params.TEST_QWEN_VL_MODEL_NAME ?: 'qwen2_5-vl-3b (default)'}"
                echo "  Pytest file selector: ${params.PYTEST_TEST_FILE ?: '(all tests)'}"
                echo "  Pytest case selector: ${params.PYTEST_TEST_CASE ?: '(all cases in selected scope)'}"
            }

            archiveArtifacts artifacts: "logs/**", allowEmptyArchive: true
            junit testResults: "logs/pytest_report_${BUILD_NUMBER}.xml", allowEmptyResults: true
            recordIssues(
                tools: [sarif(pattern: 'logs/ruff-lint.sarif', id: 'ruff', name: 'Ruff Lint')],
                qualityGates: [[threshold: 1, type: 'TOTAL', criticality: 'NOTE']],
                enabledForFailure: true
            )
        }

        cleanup {
            // Ensure resources are freed even if post fails
            script {
                try {
                    killConnector()
                    remoteExec("rm -rf ${APP_DIR} || true")
                } catch (Exception e) {
                    echo "Cleanup warning: ${e.message}"
                }
            }
        }
    }
}

// Helper functions for cleaner SSH operations
def remoteExec(String command) {
    sh """
        ssh -n ${SSH_OPTS} ${TARGET_USER}@${TARGET_IP} "${command}"
    """
}

// Kill the connector on the board without ever hanging the pipeline.
// A client-side `timeout` bounds the ssh call in case a lingering
// connector child keeps the SSH channel's stdout/stderr open, which
// would otherwise block ssh from returning until EOF.
def killConnector() {
    sh """
        timeout 30 ssh ${SSH_OPTS} ${TARGET_USER}@${TARGET_IP} "pkill -9 -f connector </dev/null >/dev/null 2>&1 || true" </dev/null || true
    """
}

def remoteCopy(String source, String dest, boolean fromRemote = false) {
    if (fromRemote) {
        sh """
            scp ${SSH_OPTS} ${TARGET_USER}@${TARGET_IP}:${source} ${dest} || {
                echo "Warning: Could not copy ${source}"
                return 0
            }
        """
    } else {
        sh """
            scp ${SSH_OPTS} ${source} ${TARGET_USER}@${TARGET_IP}:${dest}
        """
    }
}

def buildEnvVars() {
    def envVars = ""
    if (params.TEST_MODEL_NAME) {
        envVars += "TEST_MODEL_NAME='${params.TEST_MODEL_NAME}' "
    }
    if (params.TEST_QWEN_VL_MODEL_NAME) {
        envVars += "TEST_QWEN_VL_MODEL_NAME='${params.TEST_QWEN_VL_MODEL_NAME}' "
    }
    return envVars
}

def buildPytestSelectionPosargs() {
    def pytestTestFile = params.PYTEST_TEST_FILE?.trim()
    def pytestTestCase = params.PYTEST_TEST_CASE?.trim()

    if (!pytestTestFile && pytestTestCase) {
        error("PYTEST_TEST_CASE requires PYTEST_TEST_FILE to be set.")
    }

    if (!pytestTestFile) {
        return ""
    }

    def pytestNodeId = pytestTestFile
    if (pytestTestCase) {
        pytestNodeId += "::${pytestTestCase}"
    }

    return " -- ${shellSingleQuote(pytestNodeId)}"
}

def shellSingleQuote(String value) {
    return "'${value.replace("'", "'\"'\"'")}'"
}

def collectTestArtifacts() {
    def artifacts = [
        "test-results/junit-built.xml": "logs/pytest_report_${BUILD_NUMBER}.xml",
        "test-results/tox-result.json": "logs/tox-result_${BUILD_NUMBER}.json",
        "tox-output.log": "logs/tox-output_${BUILD_NUMBER}.log"
    ]

    artifacts.each { remote, local ->
        remoteCopy("${APP_DIR}/${remote}", local, true)
    }
}

def allowConcurrentBuilds() {
    // Disable concurrent builds on PRs and abort previous.
    if (env.CHANGE_ID != null) {
        properties([disableConcurrentBuilds(abortPrevious: true)])
        return false
    } else {
        properties([])
        return true
    }
}
