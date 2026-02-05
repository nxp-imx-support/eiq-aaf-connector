pipeline {
    agent any

    parameters {
        booleanParam(name: 'RUN_EVAL', defaultValue: false, description: 'Run evaluation stage')
        choice(
            name: 'BOARD_TYPE',
            choices: ["i.mx8mp-frdm", "i.mx95-frdm"],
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
    }
    
    options{
        lock(variable: 'RESOURCES', extra: [[label: params.BOARD_TYPE, resource: null, quantity: 1]], resource: null)
        timestamps()
        timeout(time: 4, unit: 'HOURS')
    }

    environment {
        TARGET_USER = "root"
        PROJECT = "eiq-aaf"
        COMPONENT = "connector"
        APP_DIR = "/${TARGET_USER}/${PROJECT}/${COMPONENT}/${BUILD_NUMBER}/"
        SUBPROJECT = "${PROJECT}-${COMPONENT}"
        ARCH = "arm64"
        SSH_OPTS = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 -o ServerAliveInterval=60"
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
                        uv sync --extra test
                    """)
                }
            }
        }

        stage('Run Tests') {
            steps {
                script {
                    def testExitCode = 0
                    def envVars = buildEnvVars()
                    
                    try {
                        sh "mkdir -p logs/"
                        
                        remoteExec("""
                            set -e
                            cd ${APP_DIR}
                            ${envVars}uv run tox -e built --result-json test-results/tox-result.json 2>&1 | tee tox-output.log
                        """)
                    } catch (Exception e) {
                        testExitCode = 1
                        echo "Tests failed: ${e.message}"
                    } finally {
                        // Collect all test artifacts
                        collectTestArtifacts()
                        
                        // Cleanup
                        remoteExec("pkill -9 connector || true")
                        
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
            }
            
            archiveArtifacts artifacts: "logs/**", allowEmptyArchive: true
            junit testResults: "logs/pytest_report_${BUILD_NUMBER}.xml", allowEmptyResults: true
        }
        
        cleanup {
            // Ensure resources are freed even if post fails
            script {
                try {
                    remoteExec("pkill -9 connector || true")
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
        ssh ${SSH_OPTS} ${TARGET_USER}@${TARGET_IP} "${command}"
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
